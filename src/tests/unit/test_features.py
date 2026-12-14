"""Поведінкові ознаки, нормування (2.1) та каркасне розбиття."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.preprocessing.splits import murcko_scaffold, scaffold_folds
from hepatox_noise.features.blocks.dynamics import instance_dynamics
from hepatox_noise.features.extract import relative_features
from hepatox_noise.core.metrics import ece
from hepatox_noise.features.blocks.spatial import local_label_agreement, morans_i, knn_indices

SMILES = ['CCO', 'c1ccccc1O', 'c1ccccc1N', 'CC(=O)Oc1ccccc1C(=O)O', 'CCN', 'C1CCCCC1',
          'c1ccc2ccccc2c1', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O']


def test_scaffold_folds_keep_scaffold_together():
    smis = ['c1ccccc1O', 'c1ccccc1N', 'c1ccccc1C', 'C1CCCCC1', 'C1CCCCC1C']
    folds = scaffold_folds(smis, n_folds=2, seed=0)
    benzene = [i for i, s in enumerate(smis) if murcko_scaffold(s) == 'c1ccccc1']
    assert len({folds[i] for i in benzene}) == 1


def test_scaffold_folds_cover_all():
    folds = scaffold_folds(SMILES, n_folds=3, seed=0)
    assert (folds >= 0).all() and len(folds) == len(SMILES)


def test_ece_is_zero_for_perfect_calibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert ece(y, p, n_bins=10) < 0.02


def test_ece_detects_miscalibration():
    rng = np.random.default_rng(0)
    p = np.full(5000, 0.9)
    y = (rng.random(5000) < 0.5).astype(int)
    assert ece(y, p, n_bins=10) > 0.3


def test_relative_features_formula():
    z = {'a': 1.5, 'ds_log_n': 7.0}
    z0 = {'a': 1.0, 'ds_log_n': 7.0}
    rel = relative_features(z, z0, delta=0.01)
    assert rel['rel_a'] == pytest.approx((1.5 - 1.0) / (1.0 + 0.01))
    # дескриптори набору не нормуються
    assert rel['ds_log_n'] == 7.0


def test_relative_features_handles_zero_baseline():
    rel = relative_features({'a': 0.5}, {'a': 0.0}, delta=0.01)
    assert np.isfinite(rel['rel_a'])


def test_instance_dynamics_aum_and_forgetting():
    # 2 фолди, 4 епохи, 3 приклади; приклад 0 вивчений, приклад 1 забувається
    traj = np.zeros((2, 4, 3), dtype=np.float32)
    traj[:, :, 0] = [0.9, 0.95, 0.97, 0.99]        # стабільно правильний (y=1)
    traj[:, :, 1] = [0.9, 0.2, 0.8, 0.1]           # нестабільний
    traj[:, :, 2] = [0.1, 0.1, 0.1, 0.1]           # стабільно неправильний
    y = np.array([1, 1, 1])
    tmask = np.ones((2, 3), dtype=bool)
    d = instance_dynamics(traj, tmask, y)
    assert d['aum'][0] > d['aum'][1] > d['aum'][2]
    assert d['forgetting'][1] >= 2
    assert d['forgetting'][0] == 0
    assert d['never_learned'][2] == 1.0
    assert d['variability'][1] > d['variability'][0]


def test_local_label_agreement_and_moran():
    # дві щільні групи з узгодженими мітками -> висока локальна узгодженість
    S = np.block([[np.full((5, 5), 0.9), np.full((5, 5), 0.05)],
                  [np.full((5, 5), 0.05), np.full((5, 5), 0.9)]]).astype(float)
    np.fill_diagonal(S, 1.0)
    y = np.array([1] * 5 + [0] * 5)
    nn, sims = knn_indices(S, 3)
    agree = local_label_agreement(y, nn, sims)
    assert agree.mean() > 0.95
    # залишки, згруповані за тими самими кластерами, дають високу автокореляцію
    resid = np.array([0.8] * 5 + [-0.8] * 5)
    assert morans_i(resid, S, nn, sims) > 0.5
    # випадкові залишки — автокореляція близька до нуля
    rng = np.random.default_rng(0)
    assert abs(morans_i(rng.normal(size=10), S, nn, sims)) < 0.6
