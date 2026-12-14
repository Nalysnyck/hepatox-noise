"""Тести вкладеного підбору гіперпараметрів та стратифікованих каркасних фолд."""
from __future__ import annotations

import numpy as np
import pytest

from hepatox_noise.core import Cfg, load_config
from hepatox_noise.preprocessing.splits import scaffold_folds
from hepatox_noise.training import tuning as tn


# --------------------------------------------------------------- каркасні фолди

SMILES = [
    'CCO', 'CCN', 'CCC', 'c1ccccc1', 'c1ccccc1C', 'c1ccccc1CC', 'c1ccccc1O',
    'c1ccncc1', 'c1ccncc1C', 'C1CCCCC1', 'C1CCCCC1C', 'C1CCNCC1', 'CC(=O)O',
    'CC(=O)N', 'c1ccc2ccccc2c1', 'c1ccc2ccccc2c1C', 'CCCCO', 'CCCCN',
    'c1ccc(cc1)S', 'C1CCOC1',
]


def test_folds_keep_scaffold_groups_together():
    """Сполуки зі спільним каркасом не розходяться між фолдами."""
    from hepatox_noise.preprocessing.splits import murcko_scaffold

    folds = scaffold_folds(SMILES, n_folds=4, seed=0)
    by_scaffold: dict[str, set[int]] = {}
    for smi, f in zip(SMILES, folds):
        sc = murcko_scaffold(smi)
        if sc:
            by_scaffold.setdefault(sc, set()).add(int(f))
    assert all(len(v) == 1 for v in by_scaffold.values())


def test_stratified_folds_also_keep_scaffold_groups_together():
    """Стратифікація не має права розривати каркасні групи (п. 2.2.4)."""
    from hepatox_noise.preprocessing.splits import murcko_scaffold

    y = np.array([i % 5 == 0 for i in range(len(SMILES))], dtype=int)
    folds = scaffold_folds(SMILES, n_folds=4, seed=0, labels=y)
    by_scaffold: dict[str, set[int]] = {}
    for smi, f in zip(SMILES, folds):
        sc = murcko_scaffold(smi)
        if sc:
            by_scaffold.setdefault(sc, set()).add(int(f))
    assert all(len(v) == 1 for v in by_scaffold.values())


def test_all_compounds_assigned():
    for labels in (None, np.array([i % 3 == 0 for i in range(len(SMILES))], dtype=int)):
        folds = scaffold_folds(SMILES, n_folds=4, seed=0, labels=labels)
        assert set(np.unique(folds)) <= {0, 1, 2, 3}
        assert (folds >= 0).all()


def test_stratification_evens_out_positive_class():
    """Головна мета стратифікації: рівномірніший розподіл рідкого класу.

    Набір навмисно робиться незбалансованим так, щоб позитивні приклади
    збігалися з кількома великими каркасними групами — саме та ситуація, через
    яку фолда може лишитися без позитивного класу.
    """
    n_folds = 4
    y = np.zeros(len(SMILES), dtype=int)
    # позитивні — лише ароматичні бензоли (велика спільна каркасна група)
    for i, smi in enumerate(SMILES):
        if smi.startswith('c1ccccc1'):
            y[i] = 1
    y[0] = 1

    def spread(labels):
        folds = scaffold_folds(SMILES, n_folds=n_folds, seed=0, labels=labels)
        rates = [float(y[folds == f].mean()) if (folds == f).any() else 0.0
                 for f in range(n_folds)]
        return max(rates) - min(rates)

    assert spread(y) <= spread(None)


def test_prepared_path_separates_fold_schemes():
    """Кеш підготовленої таблиці мусить розрізняти режими стратифікації."""
    from hepatox_noise.core import Paths
    from hepatox_noise.data.bundle import prepared_path

    cfg = load_config()
    paths = Paths.from_cfg(cfg)
    plain = dict(cfg)
    strat = dict(cfg)
    plain['data'] = {**cfg['data'], 'stratified_scaffold_folds': False}
    strat['data'] = {**cfg['data'], 'stratified_scaffold_folds': True}
    p1 = prepared_path(paths, 'dilirank', Cfg(plain))
    p2 = prepared_path(paths, 'dilirank', Cfg(strat))
    assert p1 != p2


def test_fold_labels_respects_flag():
    from hepatox_noise.data.bundle import fold_labels

    y = np.array([0, 1, 0, 1])
    off = Cfg({'data': {'stratified_scaffold_folds': False}})
    on = Cfg({'data': {'stratified_scaffold_folds': True}})
    assert fold_labels(off, y) is None
    assert fold_labels(on, y) is not None


# ------------------------------------------------------------ вкладений підбір


def test_overrides_do_not_mutate_source_config():
    """Перевизначення параметрів не має торкатися вихідної конфігурації.

    Запис через `c.meta[...]` губиться, бо `Cfg.__getattr__` повертає нову
    обгортку; цей тест фіксує, що використано саме індексацію.
    """
    cfg = load_config()
    before = dict(cfg['meta']['lgbm'])
    c2 = tn.with_overrides(cfg, 'lgbm_quantile', {'num_leaves': 999})
    assert c2['meta']['lgbm']['num_leaves'] == 999
    assert cfg['meta']['lgbm'] == before


def test_overrides_merge_rather_than_replace():
    cfg = load_config()
    c2 = tn.with_overrides(cfg, 'qrf', {'min_samples_leaf': 42})
    assert c2['meta']['qrf']['min_samples_leaf'] == 42
    # решта параметрів блоку зберігається
    assert 'n_estimators' in c2['meta']['qrf']


def test_inner_splits_never_share_a_dataset():
    """Внутрішні розбиття групуються за набором: жоден набір не в обох частинах."""
    groups = np.array(['a'] * 5 + ['b'] * 4 + ['c'] * 3 + ['d'] * 2)
    folds = tn.inner_splits(groups, max_folds=3, seed=0)
    assert folds
    for tr, va in folds:
        assert not (set(groups[tr]) & set(groups[va]))
        assert tr.sum() > 0 and va.sum() > 0


def test_inner_splits_need_at_least_two_datasets():
    assert tn.inner_splits(np.array(['a'] * 10)) == []


def test_tune_regressor_returns_config_params_without_inner_split():
    """З одним набором підбір неможливий — повертаються параметри конфігурації."""
    cfg = load_config()
    X = np.random.default_rng(0).normal(size=(20, 4))
    y = np.linspace(0.0, 0.4, 20)
    groups = np.array(['only'] * 20)
    ov, tries = tn.tune_regressor('qrf', cfg, X, y, groups)
    assert ov == {}
    assert tries.empty


def test_tune_regressor_picks_a_candidate_from_the_grid():
    cfg = load_config()
    rng = np.random.default_rng(0)
    # сигнал, який метамодель може вивчити: ціль лінійно залежить від ознаки
    X = rng.normal(size=(60, 5))
    y = np.clip(0.2 + 0.1 * X[:, 0], 0.0, 0.5)
    groups = np.repeat(['a', 'b', 'c', 'd'], 15)
    ov, tries = tn.tune_regressor('qrf', cfg, X, y, groups, max_folds=3)
    assert not tries.empty
    assert ov in tn.GRIDS['qrf']
    assert tries['score'].notna().all()


def test_score_penalises_broken_coverage():
    """За однакової точності критерій обирає інтервал із кращим покриттям.

    Обидва варіанти мають ту саму точкову оцінку, тобто той самий MAE;
    відрізняються лише шириною інтервалу, тому різниця в критерії може походити
    **лише** зі штрафу за відхилення покриття.
    """
    y = np.linspace(0.0, 0.4, 50)
    mid = y + 0.02                                  # однакове зміщення в обох варіантах
    tight_lo, tight_hi = mid - 0.001, mid + 0.001   # істинне значення поза інтервалом
    wide_lo, wide_hi = mid - 0.08, mid + 0.08       # істинне значення всередині

    from hepatox_noise.evaluation import metrics as ev
    assert ev.regression_metrics(y, tight_lo, mid, tight_hi)['picp'] == 0.0
    assert ev.regression_metrics(y, wide_lo, mid, wide_hi)['picp'] == 1.0

    assert tn._score(y, wide_lo, mid, wide_hi) < tn._score(y, tight_lo, mid, tight_hi)


@pytest.mark.parametrize('arch', sorted(tn.GRIDS))
def test_every_architecture_has_a_config_block(arch):
    cfg = load_config()
    assert arch in tn.CFG_BLOCK
    assert tn.CFG_BLOCK[arch] in cfg['meta']


def test_metrics_tables_from_several_schemes_concatenate():
    """Таблиці метрик різних схем мають зчіплюватися через `pd.concat`.

    Регресія на справжню помилку: журнал підбору спершу передавався через
    `DataFrame.attrs`. `pd.concat` порівнює `attrs` операндів через `==`, а
    порівняння двох таблиць різної форми збуджує ValueError — тобто ввімкнений
    підбір валив `train-meta` на зведенні трьох схем. Журнал тепер передається
    окремим списком, а не полем результату.
    """
    import pandas as pd

    a = pd.DataFrame({'scheme': ['lodo'], 'arch': ['qrf'], 'mae': [0.05]})
    b = pd.DataFrame({'scheme': ['lodo_oe'], 'arch': ['qrf'], 'mae': [0.08]})
    a.attrs['tuning'] = pd.DataFrame({'x': [1, 2]})
    b.attrs['tuning'] = pd.DataFrame({'x': [1]})
    with pytest.raises(ValueError):
        pd.concat([a, b], ignore_index=True)       # так було

    a.attrs.clear()
    b.attrs.clear()
    assert len(pd.concat([a, b], ignore_index=True)) == 2   # так стало


def test_lodo_evaluate_accepts_a_tuning_log_list():
    """Журнал підбору — звичайний список, який функція лише доповнює."""
    import inspect

    from hepatox_noise.training.meta import lodo_evaluate

    sig = inspect.signature(lodo_evaluate)
    assert 'tuning_log' in sig.parameters
    assert sig.parameters['tuning_log'].default is None
