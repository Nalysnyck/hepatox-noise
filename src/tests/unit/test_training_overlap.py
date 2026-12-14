"""Перетин наборів із навчальними джерелами.

Сенс цих тестів не в арифметиці, а в тому, щоб закріпити факт, який легко
загубити при зміні складу базових наборів: назва набору не свідчить про те,
чи бачила його модель. Клінічний корпус зведено з чотирьох окремих наборів
шару 03_primary, тому кожен із них є навчальними даними, хоч у переліку
базових їх немає.
"""
from __future__ import annotations

import pandas as pd
import pytest

from hepatox_noise.data import training_overlap as ov


class _Paths:
    def __init__(self, root):
        self.primary = root / '03_primary'
        self.interim = root / '02_interim'
        self.primary.mkdir(parents=True)
        self.interim.mkdir(parents=True)


class _Cfg(dict):
    """Конфігурація як відображення: `cfg['data']['base_datasets']`."""


def _write(paths, name, keys):
    pd.DataFrame({'inchikey': list(keys), 'label': [0] * len(keys)}).to_parquet(
        paths.primary / f'{name}.parquet', index=False)


@pytest.fixture()
def world(tmp_path):
    paths = _Paths(tmp_path)
    # Корпус = об'єднання двох джерел, як clinical = dilirank + liew.
    _write(paths, 'corpus', [f'K{i}' for i in range(10)])
    _write(paths, 'src_a', [f'K{i}' for i in range(5)])
    _write(paths, 'src_b', [f'K{i}' for i in range(5, 10)])
    _write(paths, 'apart', [f'Z{i}' for i in range(8)])
    _write(paths, 'half', [f'K{i}' for i in range(4)] + [f'Z{i}' for i in range(4)])
    cfg = _Cfg({'data': {'base_datasets': ['corpus__s1of3', 'corpus__s2of3']}})
    return cfg, paths


def test_корені_беруться_до_подвійного_підкреслення(world):
    cfg, _ = world
    assert ov.training_roots(cfg) == ['corpus']


def test_джерела_корпусу_визнано_навчальними(world):
    cfg, paths = world
    res = ov.compute(cfg, paths)
    d = res['datasets']
    # Обидва джерела повністю всередині корпусу, хоч базовими не названі.
    assert d['src_a']['fraction'] == 1.0
    assert d['src_b']['fraction'] == 1.0
    assert d['src_a']['is_training_source'] is False


def test_сторонній_набір_не_перетинається(world):
    cfg, paths = world
    assert ov.compute(cfg, paths)['datasets']['apart']['fraction'] == 0.0


def test_часткове_перекриття_рахується_точно(world):
    cfg, paths = world
    assert ov.compute(cfg, paths)['datasets']['half']['fraction'] == 0.5


def test_сам_корпус_позначено_джерелом(world):
    cfg, paths = world
    rec = ov.compute(cfg, paths)['datasets']['corpus']
    assert rec['is_training_source'] is True
    assert rec['fraction'] == 1.0


def test_кеш_пишеться_і_читається(world):
    cfg, paths = world
    first = ov.load(cfg, paths)
    assert (paths.interim / ov.CACHE).exists()
    assert ov.load(cfg, paths) == first


def test_пошкоджений_кеш_не_ламає_виклик(world):
    cfg, paths = world
    ov.load(cfg, paths)
    (paths.interim / ov.CACHE).write_text('{обірвано', encoding='utf-8')
    assert ov.load(cfg, paths)['datasets']['half']['fraction'] == 0.5


def test_частка_для_невідомого_набору(world):
    cfg, paths = world
    res = ov.load(cfg, paths)
    assert ov.fraction_for(res, 'half') == 0.5
    assert ov.fraction_for(res, 'такого-немає') is None
