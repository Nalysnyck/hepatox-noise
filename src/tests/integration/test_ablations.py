"""Тести модулів порівняння режимів: AUM за траєкторією та перемикачі конфігурації."""
from __future__ import annotations

import numpy as np

from hepatox_noise.analysis import chemberta_ablation as ca
from hepatox_noise.analysis import folds_ablation as fa
from hepatox_noise.core import load_config


# --------------------------------------------------------------------- AUM

def test_aum_is_high_for_confidently_correct_labels():
    """Упевнено правильна мітка дає відступ, близький до +1."""
    n_folds, n_epochs, n = 2, 4, 3
    y = np.array([1, 1, 0])
    # модель упевнено вгадує призначену мітку
    traj = np.zeros((n_folds, n_epochs, n))
    traj[:, :, 0] = 0.99
    traj[:, :, 1] = 0.99
    traj[:, :, 2] = 0.01
    tmask = np.ones((n_folds, n), dtype=bool)
    aum = ca._aum(traj, tmask, y)
    assert np.allclose(aum, 0.98, atol=0.01)


def test_aum_is_low_for_confidently_wrong_labels():
    """Мітка, якій модель упевнено суперечить, дає відступ, близький до −1."""
    traj = np.full((2, 4, 2), 0.99)
    y = np.array([1, 0])            # друга мітка суперечить прогнозу
    tmask = np.ones((2, 2), dtype=bool)
    aum = ca._aum(traj, tmask, y)
    assert aum[0] > 0.9
    assert aum[1] < -0.9


def test_aum_uses_only_folds_where_example_was_in_training():
    """Фолди, де приклад був у перевірочній частині, в AUM не входять.

    Саме в навчальній частині модель має змогу запам'ятати хибну мітку, тому
    відступ викриває її лише там.
    """
    traj = np.zeros((2, 2, 1))
    traj[0, :, 0] = 1.0             # фолда 0: приклад у навчанні, впевнено 1
    traj[1, :, 0] = 0.0             # фолда 1: приклад у перевірці, має ігноруватися
    tmask = np.array([[True], [False]])
    y = np.array([1])
    assert np.allclose(ca._aum(traj, tmask, y), 1.0)


def test_suspicion_is_the_negated_margin():
    traj = np.full((1, 3, 2), 0.8)
    tmask = np.ones((1, 2), dtype=bool)
    y = np.array([1, 0])

    class _Out:
        pass

    o = _Out()
    o.traj, o.train_mask = traj, tmask
    s = ca._suspicion_scores(o, y)
    assert np.allclose(s, -ca._aum(traj, tmask, y))
    # мітка 0 за прогнозу 0.8 підозріліша за мітку 1
    assert s[1] > s[0]


def test_suspicion_is_none_without_trajectory():
    class _Out:
        traj = None
        train_mask = None

    assert ca._suspicion_scores(_Out(), np.array([1])) is None


# ------------------------------------------------- перемикачі конфігурації

def test_chemberta_mode_switch_sets_flag_and_leaves_source_intact():
    cfg = load_config()
    before = bool((cfg['ensemble'].get('chemberta') or {}).get('finetune', False))
    ft = ca._cfg_for_mode(cfg, 'finetune')
    fr = ca._cfg_for_mode(cfg, 'frozen')
    assert ft['ensemble']['chemberta']['finetune'] is True
    assert fr['ensemble']['chemberta']['finetune'] is False
    assert bool((cfg['ensemble'].get('chemberta') or {}).get('finetune', False)) == before


def test_folds_scheme_switch_sets_flag_and_leaves_source_intact():
    cfg = load_config()
    before = bool(cfg['data'].get('stratified_scaffold_folds', False))
    st = fa._cfg_for(cfg, 'stratified')
    pl = fa._cfg_for(cfg, 'plain')
    assert st['data']['stratified_scaffold_folds'] is True
    assert pl['data']['stratified_scaffold_folds'] is False
    assert bool(cfg['data'].get('stratified_scaffold_folds', False)) == before


def test_model_class_follows_the_finetune_flag():
    from hepatox_noise.models.base import ChemBERTaFineTuneModel, ChemBERTaModel
    from hepatox_noise.training.ensemble import model_class

    cfg = load_config()
    assert model_class(ca._cfg_for_mode(cfg, 'frozen'), 'chemberta') is ChemBERTaModel
    assert (model_class(ca._cfg_for_mode(cfg, 'finetune'), 'chemberta')
            is ChemBERTaFineTuneModel)
    # решта моделей від прапорця не залежить
    for name in ('rf', 'xgb', 'knn', 'dmpnn'):
        assert model_class(ca._cfg_for_mode(cfg, 'finetune'), name) is not None


# ------------------------------------------------------- зведення порівнянь

def test_compare_returns_empty_without_two_modes():
    import pandas as pd
    df = pd.DataFrame({'mode': ['frozen'], 'dataset': ['d'], 'noise_type': ['SYM'],
                       'eps_nominal': [0.1], 'repeat': [0], 'auroc_obs': [0.7],
                       'auroc_noise_detection': [0.6], 'train_val_gap': [0.0]})
    assert ca.compare(df).empty


def test_compare_reports_paired_difference():
    import pandas as pd
    rows = []
    for i in range(5):
        rows.append({'mode': 'frozen', 'dataset': 'd', 'noise_type': 'SYM',
                     'eps_nominal': 0.1, 'repeat': i, 'auroc_obs': 0.60,
                     'auroc_noise_detection': 0.50, 'train_val_gap': 0.0})
        rows.append({'mode': 'finetune', 'dataset': 'd', 'noise_type': 'SYM',
                     'eps_nominal': 0.1, 'repeat': i, 'auroc_obs': 0.70,
                     'auroc_noise_detection': 0.55, 'train_val_gap': 0.0})
    out = ca.compare(pd.DataFrame(rows))
    row = out[out['metric'] == 'auroc_obs'].iloc[0]
    assert row['n_pairs'] == 5
    assert abs(row['delta'] - 0.10) < 1e-9


def test_composition_summary_aggregates_by_scheme():
    import pandas as pd
    df = pd.DataFrame({
        'dataset': ['a', 'a'], 'scheme': ['plain', 'stratified'], 'n': [100, 100],
        'pos_rate_overall': [0.2, 0.2], 'min_fold_pos': [3, 5],
        'max_fold_pos': [9, 6], 'min_fold_pos_rate': [0.1, 0.18],
        'max_fold_pos_rate': [0.3, 0.22], 'pos_rate_spread': [0.2, 0.04],
        'pos_rate_std': [0.08, 0.01], 'size_spread': [4, 5],
        'degenerate_folds': [1, 0]})
    s = fa.composition_summary(df)
    assert set(s['scheme']) == {'plain', 'stratified'}
    strat = s[s['scheme'] == 'stratified'].iloc[0]
    assert strat['pos_rate_spread'] < s[s['scheme'] == 'plain'].iloc[0]['pos_rate_spread']
    assert strat['degenerate_folds'] == 0
