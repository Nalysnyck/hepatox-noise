"""Реєстр навченої моделі: прив'язка, скидання, історія.

Скидання навченості — єдина дія застосунку, що зачіпає артефакти вартістю в
години обчислень. Тому перевіряється головне: вона нічого не видаляє, її можна
повторити без помилки, і повернення з історії справді повертає ті самі файли.
"""
from __future__ import annotations

import json

import pytest

from hepatox_noise.models import registry as reg


@pytest.fixture()
def models(tmp_path):
    """Каталог моделей із повним набором файлів навченої моделі."""
    d = tmp_path / '06_models'
    d.mkdir()
    (d / 'meta_model.joblib').write_bytes(b'\x00' * 64)
    (d / 'meta_model.json').write_text(
        json.dumps({'arch': 'cqrf', 'n_features': 120, 'n_meta_examples': 684}),
        encoding='utf-8')
    (d / 'instance_model.joblib').write_bytes(b'\x01' * 32)
    return d


def test_порожній_каталог_не_навчений(tmp_path):
    st = reg.state(tmp_path)
    assert st['trained'] is False
    assert st['pinned'] is None
    assert st['n_history'] == 0


def test_метамодель_без_json_не_вважається_навченою(tmp_path):
    """Без `meta_model.json` невідомо, яких ознак модель чекає."""
    (tmp_path / 'meta_model.joblib').write_bytes(b'\x00')
    assert reg.is_trained(tmp_path) is False


def test_стан_читає_опис_моделі(models):
    st = reg.state(models)
    assert st['trained'] is True
    assert st['model']['arch'] == 'cqrf'
    assert st['model']['n_features'] == 120


def test_прив_язка_записується_і_читається(models):
    reg.write_pin(models, datasets=['b', 'a'], source='reference',
                  run_id='r1', arch='cqrf', n_meta_examples=684,
                  scheme='lodo_oe', metrics={'mae': 0.0448})
    pin = reg.read_pin(models)
    assert pin is not None
    assert pin['datasets'] == ['a', 'b']          # упорядковано
    assert pin['source'] == 'reference'
    assert pin['metrics']['mae'] == 0.0448
    assert reg.state(models)['pinned']['run_id'] == 'r1'


def test_пошкоджена_прив_язка_не_ховає_модель(models):
    (models / reg.PIN_FILE).write_text('{це не json', encoding='utf-8')
    st = reg.state(models)
    assert st['trained'] is True       # модель лишається доступною
    assert st['pinned'] is None


def test_скидання_переносить_а_не_видаляє(models):
    reg.write_pin(models, datasets=['a'], source='reference')
    before = (models / 'meta_model.joblib').read_bytes()

    res = reg.reset(models)

    assert res['archived'] is True
    assert reg.is_trained(models) is False
    assert reg.read_pin(models) is None

    archived = models / reg.HISTORY_DIR / res['id']
    assert (archived / 'meta_model.joblib').read_bytes() == before
    assert (archived / reg.PIN_FILE).exists()


def test_повторне_скидання_не_помилка(models):
    reg.reset(models)
    again = reg.reset(models)
    assert again['archived'] is False
    assert 'немає навченої моделі' in again['reason']


def test_історія_описує_архів(models):
    reg.write_pin(models, datasets=['a', 'b'], source='uploaded', arch='cqrf')
    reg.reset(models)

    hist = reg.history(models)
    assert len(hist) == 1
    entry = hist[0]
    assert entry['arch'] == 'cqrf'
    assert entry['pinned']['datasets'] == ['a', 'b']
    assert entry['size_bytes'] > 0
    assert 'meta_model.joblib' in entry['files']


def test_повернення_з_історії_відновлює_файли(models):
    reg.write_pin(models, datasets=['перший'], source='reference')
    original = (models / 'meta_model.joblib').read_bytes()
    archive = reg.reset(models)['id']

    # На місце старої стала інша модель.
    (models / 'meta_model.joblib').write_bytes(b'\x09' * 16)
    (models / 'meta_model.json').write_text('{"arch": "qrf"}', encoding='utf-8')

    res = reg.restore(models, archive)

    assert res['restored'] == archive
    assert (models / 'meta_model.joblib').read_bytes() == original
    assert reg.read_pin(models)['datasets'] == ['перший']
    # Та, що стояла до повернення, теж не зникла.
    assert res['previous']['archived'] is True
    assert len(reg.history(models)) == 2


def test_невідомий_архів(models, tmp_path):
    with pytest.raises(FileNotFoundError):
        reg.restore(models, 'такого-немає')
