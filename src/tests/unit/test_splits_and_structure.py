"""Інваріанти схем перевірки, каркасних шардів і блоків ознак-сигнатур.

Тести тут охороняють саме ті твердження, на яких тримаються наукові висновки
роботи: що розбиття не протікають, що шарди незалежні за хімією і що блоки
ознак справді реагують на ту властивість, заради якої їх введено.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.data.bundle import parse_shard, scaffold_shards
from hepatox_noise.preprocessing.splits import murcko_scaffold
from hepatox_noise.preprocessing.standardize import deduplicate
from hepatox_noise.features.blocks.structure import (asymmetry_block,
                                              cluster_concentration_block,
                                              confident_error_block)
from hepatox_noise.evaluation.schemes import (family_of, grouped_bootstrap_ci, splits)

SMILES = [
    'CC(=O)Oc1ccccc1C(=O)O', 'CC(=O)Nc1ccc(O)cc1', 'c1ccccc1', 'CCO',
    'c1ccc2ccccc2c1', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'CN1CCC[C@H]1c1cccnc1',
    'Clc1ccccc1', 'CCN(CC)CC', 'c1ccc(cc1)c1ccccc1', 'CCCCO',
    'O=C(O)c1ccccc1O', 'c1ccc2[nH]ccc2c1', 'CCCCCC', 'c1ccncc1',
]


# ------------------------------------------------------------ каркасні шарди

def test_shard_name_parsing():
    assert parse_shard('tox21_srmmp__s1of3') == ('tox21_srmmp', 1, 3)
    assert parse_shard('dilirank') is None
    assert parse_shard('a__b__s2of5') == ('a__b', 2, 5)


@pytest.mark.parametrize('n_shards', [2, 3])
def test_shards_do_not_split_scaffolds(n_shards):
    """Головна вимога ADR-0004: жоден каркас не потрапляє у два шарди."""
    smiles = SMILES * 4
    assign = scaffold_shards(smiles, n_shards, seed=1)
    by_scaffold: dict[str, set[int]] = {}
    for smi, sh in zip(smiles, assign):
        sc = murcko_scaffold(smi)
        if sc:
            by_scaffold.setdefault(sc, set()).add(int(sh))
    crossing = {k: v for k, v in by_scaffold.items() if len(v) > 1}
    assert not crossing, f'каркаси у кількох шардах: {crossing}'


def test_shards_are_balanced_and_complete():
    smiles = SMILES * 6
    assign = scaffold_shards(smiles, 3, seed=2)
    counts = np.bincount(assign, minlength=3)
    assert assign.min() >= 0, 'є сполуки без шарда'
    assert counts.sum() == len(smiles)
    # жоден шард не має бути порожнім або поглинути майже все
    assert counts.min() > 0
    assert counts.max() <= 0.75 * len(smiles)


def test_shards_are_deterministic():
    a = scaffold_shards(SMILES * 3, 3, seed=7)
    b = scaffold_shards(SMILES * 3, 3, seed=7)
    assert np.array_equal(a, b)


# ------------------------------------------------------------- схеми перевірки

@pytest.fixture
def meta_frame():
    rows = []
    for ds in ('a', 'b', 'c', 'd'):
        for t in ('SYM', 'ASYM', 'STRUCT', 'IDN'):
            for i in range(3):
                rows.append({'uid': f'{ds}_{t}_{i}', 'dataset': ds, 'noise_type': t})
    return pd.DataFrame(rows)


@pytest.fixture
def overlap():
    # a та b сильно перетинаються; c і d незалежні
    M = pd.DataFrame(np.eye(4), index=list('abcd'), columns=list('abcd'))
    M.loc['a', 'b'] = M.loc['b', 'a'] = 0.9
    M.loc['a', 'c'] = M.loc['c', 'a'] = 0.05
    return M


def test_lodo_uses_every_other_dataset(meta_frame):
    sp = splits(meta_frame, scheme='lodo')
    assert len(sp) == 4
    for s in sp:
        assert s['test_mask'].sum() == 12
        assert s['train_mask'].sum() == 36
        assert s['excluded'] == []


def test_lodo_oe_excludes_overlapping_datasets(meta_frame, overlap):
    """Ключова вимога: набір із великим перетином не лишається в навчанні."""
    sp = {s['name']: s for s in splits(meta_frame, scheme='lodo_oe',
                                       overlap=overlap, max_overlap=0.25)}
    assert 'b' in sp['a']['excluded'], 'набір b перетинається з a на 0,9'
    assert 'c' not in sp['a']['excluded']
    # у навчальній частині справді немає виключеного набору
    train_ds = set(meta_frame.loc[sp['a']['train_mask'], 'dataset'])
    assert 'b' not in train_ds and 'a' not in train_ds


def test_no_split_leaks_test_dataset_into_training(meta_frame, overlap):
    for scheme in ('lodo', 'losfo', 'lodo_oe'):
        for s in splits(meta_frame, scheme=scheme, overlap=overlap):
            assert not (s['test_mask'] & s['train_mask']).any(), scheme


def test_family_of_handles_shards():
    assert family_of('tox21_srmmp__s2of3') == family_of('tox21_srmmp') == 'invitro'
    assert family_of('dilirank') == 'clinical'


def test_grouped_bootstrap_is_wider_than_naive():
    """Ресемплінг наборів має давати ширший інтервал, ніж ресемплінг рядків.

    Мета-приклади того самого набору залежні, тому інтервал за рядками
    надто оптимістичний — саме через це введено груповий бутстреп.
    """
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(5), 40)
    # сильний ефект набору: середнє зміщене для кожної групи
    values = rng.normal(0, 0.05, 200) + np.repeat(rng.normal(0, 0.3, 5), 40)

    _, lo_g, hi_g = grouped_bootstrap_ci(values, groups, n_boot=400, seed=1)
    _, lo_r, hi_r = grouped_bootstrap_ci(values, np.arange(200), n_boot=400, seed=1)
    assert (hi_g - lo_g) > (hi_r - lo_r)


# ------------------------------------------------- дедуплікація з конфліктами

def test_conflicting_duplicates_are_dropped_not_kept():
    """ADR-0002: суперечливі мітки вилучаються, а не розв'язуються довільно."""
    df = pd.DataFrame({
        'inchikey': ['K1', 'K1', 'K2', 'K2', 'K3'],
        'label': [1, 0, 1, 1, 0],
        'name': list('abcde'),
    })
    kept, dups, stats = deduplicate(df)
    assert 'K1' not in set(kept['inchikey']), 'конфліктна структура лишилася'
    assert set(kept['inchikey']) == {'K2', 'K3'}
    assert stats['conflicting_structures'] == 1
    assert stats['conflicting_rows_dropped'] == 2
    assert stats['consistent_duplicates_collapsed'] == 1
    assert len(dups) == 4            # усі рядки K1 та K2 — у звіті


# ----------------------------------------------------- блоки ознак-сигнатур

def _oof(p: np.ndarray) -> dict[str, np.ndarray]:
    return {m: np.clip(p, 1e-4, 1 - 1e-4) for m in ('rf', 'xgb', 'knn')}


def test_cluster_block_detects_clustered_losses():
    """Втрати, зосереджені в одному кластері, мають давати високий z-бал."""
    n = 300
    clusters = np.repeat(np.arange(10), 30)
    y = np.zeros(n, dtype=int)
    p = np.full(n, 0.05)
    # у кластері 3 мітки протилежні прогнозу — втрати зосереджені саме там
    y[clusters == 3] = 1

    hit = cluster_concentration_block(y, _oof(p), clusters, seed=0, n_perm=120)
    flat = cluster_concentration_block(np.zeros(n, dtype=int), _oof(p), clusters,
                                       seed=0, n_perm=120)
    assert hit['cl_perm_z'] > flat['cl_perm_z']
    assert hit['cl_gini'] > flat['cl_gini']
    assert hit['cl_icc'] > flat['cl_icc']


def test_asymmetry_block_detects_class_skew():
    """Коли помиляється переважно один клас, асиметрія втрат має зрости."""
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.5).astype(int)
    good = np.where(y == 1, 0.9, 0.1)

    skewed = good.copy()
    pos = np.where(y == 1)[0][:80]
    skewed[pos] = 0.1                      # помиляємось лише на позитивних

    a_sk = asymmetry_block(y, _oof(skewed))
    a_ok = asymmetry_block(y, _oof(good))
    assert abs(a_sk['as_loss_diff_norm']) > abs(a_ok['as_loss_diff_norm'])
    assert a_sk['as_err_ratio'] > a_ok['as_err_ratio']


def test_confident_error_block_separates_boundary_from_uniform_noise():
    """Симетричний шум створює впевнені помилки, межовий — майже ні."""
    rng = np.random.default_rng(1)
    n = 600
    p = rng.random(n)                       # прогнози по всьому діапазону
    y = (p > 0.5).astype(int)               # ідеальна згода

    # шум біля межі: псуємо мітки з найменшим запасом
    margin = np.abs(p - 0.5)
    boundary = np.argsort(margin)[:60]
    y_idn = y.copy()
    y_idn[boundary] ^= 1

    # симетричний шум: псуємо випадкові мітки
    y_sym = y.copy()
    y_sym[rng.choice(n, 60, replace=False)] ^= 1

    idn = confident_error_block(y_idn, _oof(p))
    sym = confident_error_block(y_sym, _oof(p))
    assert sym['ce_conf10_err_frac'] > idn['ce_conf10_err_frac']
    assert idn['ce_tail_unc_lift'] > sym['ce_tail_unc_lift']


# ------------------------------------------------- вибір архітектури метамоделі

def _summary(maes, picps):
    s = pd.DataFrame({'arch': ['mlp_pinball', 'lgbm_quantile', 'cqr', 'qrf'],
                      'mae': maes, 'picp': picps})
    s['picp_dev'] = (s['picp'] - 0.90).abs()
    return s


def test_architecture_choice_prefers_valid_coverage_over_lowest_mae():
    """Інтервал, що не покриває, не компенсується малою похибкою оцінки."""
    from hepatox_noise.training.meta import pick_architecture

    # MLP має найменший MAE, але покриття 0,17 замість 0,90
    s = _summary([0.0748, 0.0899, 0.0945, 0.1068], [0.169, 0.546, 0.848, 0.767])
    assert pick_architecture(s) == 'cqr'


def test_architecture_choice_uses_mae_when_coverage_is_acceptable():
    from hepatox_noise.training.meta import pick_architecture

    # у допуску за покриттям — mlp_pinball і cqr; серед них менший MAE в mlp
    s = _summary([0.030, 0.040, 0.035, 0.050], [0.89, 0.60, 0.91, 0.70])
    assert pick_architecture(s) == 'mlp_pinball'


# ------------------------------------------ поправка на множинні порівняння

def test_holm_correction_matches_known_values():
    from hepatox_noise.evaluation.metrics import holm_correction

    # m = 3: найменше p множиться на 3, наступне на 2, останнє на 1,
    # з накопиченням максимуму (монотонність)
    assert holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # поправка не може зменшити p-значення
    raw = [0.2, 0.01, 0.5]
    adj = holm_correction(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    # і не виходить за одиницю
    assert all(a <= 1.0 for a in holm_correction([0.6, 0.7, 0.8]))


def test_holm_is_monotone_in_rank():
    """Скориговані p-значення не можуть спадати з рангом сирого p."""
    from hepatox_noise.evaluation.metrics import holm_correction

    raw = [0.001, 0.002, 0.03, 0.04, 0.2]
    adj = holm_correction(raw)
    order = np.argsort(raw)
    seq = [adj[i] for i in order]
    assert all(b >= a for a, b in zip(seq, seq[1:]))


# ------------------------------------------- закон композиції рівнів шуму

def test_noise_composition_matches_simulation():
    """ε_повний = ε₀(1−ε_s) + (1−ε₀)ε_s — перевірка імітацією.

    Перевертання не додаються: якщо мітка вже хибна і її перевертає другий
    механізм, вона стає правильною. Саме на цій формулі тримається очікуване
    значення в наскрізній валідації.
    """
    from hepatox_noise.analysis.spike import expected_epsilon

    rng = np.random.default_rng(0)
    n = 200_000
    for eps0 in (0.0, 0.05, 0.12, 0.30):
        for eps_s in (0.0, 0.08, 0.20, 0.45):
            y_true = (rng.random(n) < 0.5).astype(int)
            y_obs = np.where(rng.random(n) < eps0, 1 - y_true, y_true)
            y_fin = np.where(rng.random(n) < eps_s, 1 - y_obs, y_obs)
            empirical = float((y_fin != y_true).mean())
            assert expected_epsilon(eps0, eps_s) == pytest.approx(empirical, abs=0.004), \
                f'eps0={eps0} eps_s={eps_s}'


def test_noise_composition_is_symmetric_and_bounded():
    from hepatox_noise.analysis.spike import expected_epsilon

    # порядок внесення не має значення
    assert expected_epsilon(0.1, 0.3) == pytest.approx(expected_epsilon(0.3, 0.1))
    # подвійне перевертання повертає мітку: ε=0.5 поглинає будь-який ε₀
    assert expected_epsilon(0.37, 0.5) == pytest.approx(0.5)
    # рівень ніколи не перевищує 1 і не падає нижче 0
    for a in (0.0, 0.2, 0.5, 0.9):
        for b in (0.0, 0.2, 0.5, 0.9):
            assert 0.0 <= expected_epsilon(a, b) <= 1.0


# ---------------------------------------- відбір копій для поверхні ε

def _surface_meta():
    rows = []
    for ds in ('a', 'b'):
        rows.append({'uid': f'{ds}_clean', 'dataset': ds, 'noise_type': 'CLEAN',
                     'eps_nominal': 0.0})
        for t in ('SYM', 'IDN'):
            for lv in (0.05, 0.14, 0.25, 0.40):
                rows.append({'uid': f'{ds}_{t}_{lv}', 'dataset': ds,
                             'noise_type': t, 'eps_nominal': lv})
    return pd.DataFrame(rows)


def test_surface_selection_interleaves_levels():
    """Будь-який префікс переліку має покривати і чисті копії, і зашумлені.

    Інакше обмеження кількості копій залишило б саму лише нульову лінію, і
    поверхня звелася б до одного рядка.
    """
    from hepatox_noise.analysis.robustness import select_surface_uids

    m = _surface_meta()
    uids = select_surface_uids(m, (0.05, 0.14, 0.25, 0.40))
    assert len(uids) == len(set(uids)), 'у переліку є повтори'

    head = m.set_index('uid').loc[uids[:6]]
    assert (head['noise_type'] == 'CLEAN').any(), 'немає чистої копії'
    assert (head['noise_type'] != 'CLEAN').any(), 'немає зашумленої копії'
    assert head['eps_nominal'].nunique() >= 3, 'замало різних рівнів у префіксі'


def test_surface_selection_can_skip_clean():
    from hepatox_noise.analysis.robustness import select_surface_uids

    m = _surface_meta()
    uids = select_surface_uids(m, (0.05, 0.25), include_clean=False)
    kinds = set(m.set_index('uid').loc[uids, 'noise_type'])
    assert 'CLEAN' not in kinds


# --------------------------------- післяобробка прогнозів метамоделі

def test_sort_triple_orders_and_clips():
    """Межі мають бути впорядковані і лежати в області визначення ε."""
    from hepatox_noise.models.meta import sort_triple

    lo, mid, hi = sort_triple(np.array([0.30]), np.array([0.10]), np.array([0.20]))
    assert (lo[0], mid[0], hi[0]) == pytest.approx((0.10, 0.20, 0.30))

    # екстраполяція за межі [0; 0.5] обрізається
    lo, mid, hi = sort_triple(np.array([-0.4]), np.array([1.04]), np.array([0.3]))
    assert lo[0] == pytest.approx(0.0)
    assert hi[0] == pytest.approx(0.5)
    assert 0.0 <= mid[0] <= 0.5


def test_sort_triple_keeps_order_after_clipping():
    from hepatox_noise.models.meta import sort_triple

    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(0.2, 0.5, 300) for _ in range(3))
    lo, mid, hi = sort_triple(a, b, c)
    assert np.all(lo <= mid) and np.all(mid <= hi)
    assert np.all(lo >= 0.0) and np.all(hi <= 0.5)


def test_robustness_selection_spans_datasets_and_levels():
    """Короткий префікс переліку має покривати всі набори, а не вичерпуватись
    на першому: інакше висновок про цінність ε̂ стосувався б одного набору."""
    from hepatox_noise.analysis.robustness import select_uids

    rows = []
    for ds in ('a', 'b', 'c'):
        for t in ('SYM', 'ASYM', 'STRUCT', 'IDN'):
            for lv in (0.05, 0.11, 0.20, 0.30):
                rows.append({'uid': f'{ds}_{t}_{lv}', 'dataset': ds,
                             'noise_type': t, 'eps_nominal': lv})
    m = pd.DataFrame(rows)

    uids = select_uids(m, [0.05, 0.11, 0.20, 0.30])
    assert len(uids) == len(set(uids))

    head = m.set_index('uid').loc[uids[:6]]
    assert head['dataset'].nunique() == 3, 'префікс не покриває всі набори'

    full = m.set_index('uid').loc[uids]
    assert full['dataset'].nunique() == 3
    assert full['eps_nominal'].nunique() == 4, 'покрито не всі рівні'
    assert full['noise_type'].nunique() >= 3, 'замало різних типів шуму'
