"""Інваріанти генератора синтетичного шуму (п. 2.3.1)."""
from __future__ import annotations

import numpy as np
import pytest

from hepatox_noise.noise.inject import (inject_asymmetric,
                                        inject_instance_dependent,
                                        inject_structured, inject_symmetric,
                                        _flip_exact)


@pytest.fixture
def labels():
    rng = np.random.default_rng(0)
    return (rng.random(1000) < 0.6).astype(int)


@pytest.mark.parametrize('eps', [0.0, 0.05, 0.2, 0.45])
def test_symmetric_exact_rate(labels, eps):
    mask, _ = inject_symmetric(labels, eps, np.random.default_rng(1))
    assert mask.sum() == round(eps * len(labels))


@pytest.mark.parametrize('kappa', [2, 3, 5])
def test_asymmetric_keeps_integral_level_and_direction(labels, kappa):
    eps = 0.2
    mask, p = inject_asymmetric(labels, eps, np.random.default_rng(2), kappa)
    # інтегральний рівень збігається із заданим
    assert mask.sum() == round(eps * len(labels))
    # негативні мітки спотворюються частіше за позитивні
    rate_neg = mask[labels == 0].mean()
    rate_pos = mask[labels == 1].mean()
    assert rate_neg > rate_pos
    assert p['p_neg'] == pytest.approx(kappa * p['p_pos'], rel=1e-9)


def test_structured_is_localized(labels):
    # три щільні кластери по 150 елементів + решта одноелементні
    clusters = np.arange(len(labels)) + 100
    clusters[:150] = 0
    clusters[150:300] = 1
    clusters[300:450] = 2
    eps = 0.2
    mask, p = inject_structured(labels, eps, np.random.default_rng(3), clusters,
                                in_cluster_rate=0.85, in_cluster_share=0.85)
    assert mask.sum() == round(eps * len(labels))
    # переважна більшість перевертань — усередині обраних кластерів
    assert p['in_cluster_flip_share'] >= 0.8
    assert p['p_out'] < 0.85


@pytest.mark.parametrize('eps', [0.05, 0.2, 0.4])
def test_instance_dependent_concentrates_near_boundary(labels, eps):
    """IDN має зберігати точний рівень і зосереджувати шум на складних прикладах."""
    rng = np.random.default_rng(7)
    difficulty = rng.random(len(labels))
    mask, p = inject_instance_dependent(labels, eps, np.random.default_rng(8),
                                        difficulty, tau=0.15)
    assert mask.sum() == round(eps * len(labels))
    # за відсутності ефекту середній ранг складності зіпсованих міток був би 0,5
    assert p['mean_rank_flipped'] > 0.65, p


def test_instance_dependent_degenerates_to_symmetric(labels):
    """За однакової складності всіх прикладів IDN не має переваг за складністю."""
    mask, p = inject_instance_dependent(labels, 0.2, np.random.default_rng(9),
                                        np.zeros(len(labels)), tau=0.15)
    assert mask.sum() == round(0.2 * len(labels))
    assert p['mean_rank_flipped'] == pytest.approx(0.5, abs=0.06)


def test_all_types_have_identical_flip_count(labels):
    clusters = np.repeat(np.arange(50), len(labels) // 50)
    difficulty = np.random.default_rng(10).random(len(labels))
    eps = 0.14
    counts = {
        'SYM': inject_symmetric(labels, eps, np.random.default_rng(4))[0].sum(),
        'ASYM': inject_asymmetric(labels, eps, np.random.default_rng(5), 3)[0].sum(),
        'STRUCT': inject_structured(labels, eps, np.random.default_rng(6), clusters)[0].sum(),
        'IDN': inject_instance_dependent(labels, eps, np.random.default_rng(7),
                                         difficulty)[0].sum(),
    }
    assert len(set(counts.values())) == 1, counts


def test_flip_exact_respects_weights():
    rng = np.random.default_rng(7)
    w = np.concatenate([np.full(100, 10.0), np.full(900, 0.1)])
    mask = _flip_exact(rng, w, 100)
    assert mask.sum() == 100
    # вибір зосереджений на елементах з високою вагою
    assert mask[:100].sum() > 70
