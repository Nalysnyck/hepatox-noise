"""Збережена метамодель мусить завантажуватися після переміщення модулів.

Чому це окремий тест. `data/06_models/meta_model.joblib` — 18 МБ, результат
півгодинного прогону `train-meta`. Файл містить посилання на
`hepatox_noise.config` і `hepatox_noise.meta.models`: pickle зберігає клас як
«модуль + ім'я». Якщо модуль зникне або перестане експортувати клас, модель
стане незавантажуваною, і її доведеться навчати заново — а числа в
пояснювальній записці посилаються саме на цей файл.

Тест пропускається, якщо моделі немає (чисте робоче дерево).
"""
from __future__ import annotations

import json

import pytest

from hepatox_noise.core import Paths, load_config


@pytest.fixture(scope='module')
def model_paths():
    return Paths.from_cfg(load_config('default'))


def test_config_module_still_exports_pickled_names():
    """Шлях, на який посилається pickle, мусить лишатися робочим."""
    import hepatox_noise.config as legacy

    for name in ('Cfg', 'Paths', 'load_config', 'set_seed', 'env_versions'):
        assert hasattr(legacy, name), f'hepatox_noise.config.{name} зник'


def test_meta_model_loads_and_predicts(model_paths):
    import joblib

    p = model_paths.models / 'meta_model.joblib'
    if not p.exists():
        pytest.skip('метамодель не навчена')
    bundle = joblib.load(p)
    assert bundle['arch'], 'у збереженій моделі немає архітектури'
    assert bundle['feature_cols'], 'у збереженій моделі немає переліку ознак'

    from hepatox_noise.training.meta import predict_meta

    pred = predict_meta(bundle, {c: 0.0 for c in bundle['feature_cols']})
    assert 0.0 <= pred['eps_hat'] <= 0.5, 'оцінка поза областю визначення'
    assert pred['eps_lo'] <= pred['eps_hat'] <= pred['eps_hi']


def test_instance_model_loads(model_paths):
    import joblib

    p = model_paths.models / 'instance_model.joblib'
    if not p.exists():
        pytest.skip('модель рівня прикладу не навчена')
    assert joblib.load(p) is not None


def test_reported_targets_match_primary_scheme(model_paths):
    """`meta_targets.json` має відповідати основній схемі звітування.

    Перевірка з'явилася після того, як три джерела дали різні числа для тієї
    самої архітектури: `meta_targets.json` рахує за основною схемою
    (`lodo_oe`), а `lodo_summary_all_schemes.csv` — усереднено по всіх схемах
    разом, тобто змішує режими з різницею в 3,4 раза.
    """
    import pandas as pd

    tp = model_paths.reporting / 'meta_targets.json'
    mp = model_paths.reporting / 'lodo_metrics.csv'
    if not (tp.exists() and mp.exists()):
        pytest.skip('немає артефактів train-meta')

    from hepatox_noise.training.meta import summarize_lodo

    targets = json.loads(tp.read_text(encoding='utf-8'))
    arch = targets['arch']
    metrics = pd.read_csv(mp)
    schemes = set(metrics['scheme'])
    primary = next(s for s in ('lodo_oe', 'losfo', 'lodo') if s in schemes)

    row = summarize_lodo(metrics[metrics['scheme'] == primary])
    row = row[row['arch'] == arch]
    if row.empty:
        pytest.skip(f'архітектури {arch} немає в метриках схеми {primary}')
    mae = float(row.iloc[0]['mae'])
    reported = float(targets['targets']['mae']['value'])
    assert abs(mae - reported) < 5e-4, (
        f'MAE у meta_targets.json ({reported}) не відповідає схемі {primary} '
        f'({mae:.4f})')
