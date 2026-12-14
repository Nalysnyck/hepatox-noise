"""Коректність конформного калібрування та його шумостійких корекцій (п. 2.3.7)."""
from __future__ import annotations

import numpy as np
import pytest

from hepatox_noise.evaluation.conformal import split_cp as cp


def _synthetic(n=4000, eps=0.0, seed=0):
    """Добре відкалібрований класифікатор + симетричний шум у мітках."""
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0.02, 0.98, size=n)
    y_true = (rng.random(n) < p1).astype(int)
    flip = rng.random(n) < eps
    y_obs = np.where(flip, 1 - y_true, y_true)
    return p1, y_true, y_obs


def test_threshold_order_statistic():
    s = np.linspace(0, 1, 100)
    q = cp.conformal_threshold(s, 0.1)
    # ⌈(n+1)(1-α)⌉-та порядкова статистика
    assert q == pytest.approx(s[int(np.ceil(101 * 0.9)) - 1])


def test_split_conformal_covers_without_noise():
    p1, y_true, y_obs = _synthetic(eps=0.0, seed=1)
    half = len(p1) // 2
    r = cp.split_conformal(p1[:half], y_obs[:half], p1[half:], y_true[half:], y_obs[half:],
                           alpha=0.1)
    assert r.coverage_true == pytest.approx(0.9, abs=0.03)


def test_noise_matrix_and_posterior_are_consistent():
    M = cp.noise_matrix(0.2, 'SYM')
    assert M[0, 1] == pytest.approx(0.2)
    assert np.allclose(M.sum(axis=1), 1.0)
    post = cp.true_label_posterior(M, 0.5)
    assert np.allclose(post.sum(axis=0), 1.0)
    # за симетричного шуму 0.2 правильна мітка все ще найімовірніша
    assert post[0, 0] > post[1, 0]


def test_asymmetric_noise_matrix_direction():
    M = cp.noise_matrix(0.2, 'ASYM', pos_rate=0.5, kappa=3.0)
    # негативна мітка (рядок 0) спотворюється частіше
    assert M[0, 1] > M[1, 0]


def test_correction_restores_true_coverage_under_noise():
    """Корекція з відомим ε наближає покриття щодо істинних міток до номіналу."""
    eps, alpha = 0.25, 0.1
    p1, y_true, y_obs = _synthetic(eps=eps, seed=2)
    half = len(p1) // 2
    args = (p1[:half], y_obs[:half], p1[half:], y_true[half:], y_obs[half:])
    naive = cp.split_conformal(*args, alpha=alpha)
    corr = cp.noise_corrected_conformal(*args, eps=eps, alpha=alpha, kind='SYM')
    # скоригований варіант ближчий до номіналу за наївний
    assert abs(corr.coverage_true - 0.9) <= abs(naive.coverage_true - 0.9) + 0.02
    # і не дає тривіальних двоелементних множин
    assert corr.avg_set_size < 2.0


def test_sorted_triple_is_monotone():
    from hepatox_noise.models.meta import sort_triple

    lo, mid, hi = sort_triple(np.array([0.3]), np.array([0.1]), np.array([0.2]))
    assert lo <= mid <= hi


def test_pinball_loss_is_asymmetric():
    from hepatox_noise.models.meta import pinball_loss

    y = np.array([1.0])
    under = pinball_loss(y, np.array([0.5]), 0.95)   # заниження
    over = pinball_loss(y, np.array([1.5]), 0.95)    # завищення
    assert under > over
