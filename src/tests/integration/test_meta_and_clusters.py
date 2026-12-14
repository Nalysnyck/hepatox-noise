"""Мета-рівень: відбір ознак, LODO-оцінювання; локалізація кластерів (п. 2.3.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.core import load_config
from hepatox_noise.inference.clusters import benjamini_hochberg, permutation_test
from hepatox_noise.evaluation import metrics as ev
from hepatox_noise.features import selection as ft


@pytest.fixture(scope='module')
def cfg():
    return load_config('smoke')


def _fake_meta(n_per=40, seed=0):
    """Штучна мета-вибірка: одна інформативна ознака + дублікат + шум."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds in ('a', 'b', 'c'):
        for t in ('SYM', 'ASYM', 'STRUCT'):
            for _ in range(n_per):
                eps = rng.uniform(0.02, 0.45)
                rows.append({
                    'uid': f'{ds}_{t}_{len(rows)}', 'dataset': ds, 'noise_type': t,
                    'eps_nominal': eps, 'eps_actual': eps, 'repeat': 0, 'seed': 0,
                    'kappa': np.nan, 'n': 500, 'delta_pos_rate': 0.0, 'elapsed_s': 1.0,
                    'rel_signal': eps * 3 + rng.normal(0, 0.05),
                    'rel_signal_copy': eps * 3 + rng.normal(0, 0.05) + 1e-9,
                    'rel_type_signal': {'SYM': 0.0, 'ASYM': 1.0, 'STRUCT': 2.0}[t]
                                       + rng.normal(0, 0.2),
                    'rel_noise': rng.normal(size=1)[0],
                    'rel_constant': 1.0,
                    'ds_log_n': np.log(500), 'ds_pos_rate': 0.5, 'ds_mean_sim': 0.2,
                })
    return pd.DataFrame(rows)


def test_candidate_columns_exclude_blocklist_and_abs():
    df = _fake_meta(3)
    df['abs_something'] = 1.0
    cols = ft.candidate_columns(df)
    assert 'ds_pos_rate' not in cols
    assert 'abs_something' not in cols
    assert 'rel_signal' in cols and 'ds_log_n' in cols


def test_select_features_drops_constant_and_duplicate():
    df = _fake_meta()
    cand = ft.candidate_columns(df)
    tgt = ft.targets(df)
    cols = ft.select_features(df[cand], max_features=10, eps=tgt['eps'], types=tgt['type'])
    assert 'rel_constant' not in cols
    # з пари майже тотожних ознак залишається рівно одна
    assert len({'rel_signal', 'rel_signal_copy'} & set(cols)) == 1
    assert 'rel_type_signal' in cols


def test_lodo_evaluate_recovers_signal(cfg):
    from hepatox_noise.training.meta import lodo_evaluate, pick_architecture, summarize_lodo

    meta = _fake_meta()
    metrics, preds = lodo_evaluate(cfg, meta, architectures=['lgbm_quantile'],
                                   max_features=8, seed=0)
    s = summarize_lodo(metrics)
    reg = s[s['arch'] == 'lgbm_quantile'].iloc[0]
    assert reg['mae'] < 0.05          # сигнал відтворюється
    assert reg['r2'] > 0.85
    clf = s[s['arch'] == 'type_clf'].iloc[0]
    assert clf['type_bacc'] > 0.75
    assert pick_architecture(s) == 'lgbm_quantile'
    assert set(preds['dataset'].unique()) == {'a', 'b', 'c'}


def test_regression_metrics_picp_and_mpiw():
    y = np.array([0.1, 0.2, 0.3, 0.4])
    m = ev.regression_metrics(y, y - 0.05, y, y + 0.05)
    assert m['mae'] == pytest.approx(0.0)
    assert m['picp'] == 1.0
    assert m['mpiw'] == pytest.approx(0.1)


def test_check_targets_flags_met_and_unmet():
    out = ev.check_targets({'mae': 0.04, 'r2': 0.5, 'picp': 0.90})
    assert out['mae']['met'] and out['picp']['met']
    assert not out['r2']['met']


def test_benjamini_hochberg_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.04, 0.2, 0.9])
    sig, adj = benjamini_hochberg(p, 0.05)
    assert (adj >= p - 1e-12).all() and (adj <= 1.0).all()
    assert sig[0] and not sig[-1]
    assert (np.diff(adj) >= -1e-12).all()


def test_permutation_test_detects_enriched_cluster():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 25)
    s = rng.uniform(0, 0.2, size=500)
    s[clusters == 7] = rng.uniform(0.8, 1.0, size=25)      # штучно «зашумлений» кластер
    tab = permutation_test(s, clusters, n_perm=500, seed=0)
    top = tab.iloc[0]
    assert int(top['cluster']) == 7
    assert top['p_value'] < 0.01
    # решта кластерів не є значущими
    assert (tab.iloc[1:]['p_value'] > 0.01).mean() > 0.8
