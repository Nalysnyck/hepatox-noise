"""Експериментальна перевірка модуля калібрування: порівняння чотирьох варіантів (п. 2.3.7).

1) Оракул          — точно відомий істинний ε (лише на синтетичних даних);
2) Наївний         — стандартне конформне прогнозування на зашумлених мітках [32];
3) Запропонований  — корекція з підстановкою ε̂ від розробленої системи;
4) Консервативний  — корекція з підстановкою верхньої межі довірчого інтервалу ε̂hi.

Додатково виконується аналіз чутливості: покриття та середній розмір
передбачувальних множин для всього діапазону [ε̂lo, ε̂hi].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import split_cp as cp


def _split_cal_test(n: int, folds: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Калібрувальна/тестова частини за каркасними фолдами (обмінюваність на рівні каркасів)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(folds)
    rng.shuffle(uniq)
    cal_folds = set(uniq[:max(1, len(uniq) // 2)].tolist())
    cal = np.array([f in cal_folds for f in folds])
    return np.where(cal)[0], np.where(~cal)[0]


def run_comparison(p1: np.ndarray, y_obs: np.ndarray, y_true: np.ndarray, folds: np.ndarray,
                   eps_true: float, eps_hat: float, eps_lo: float, eps_hi: float,
                   alpha: float = 0.1, kind: str = 'SYM', kappa: float = 1.0,
                   seed: int = 0) -> pd.DataFrame:
    """Чотири варіанти калібрування на одній зашумленій копії набору."""
    cal, test = _split_cal_test(len(y_obs), folds, seed)
    args = (p1[cal], y_obs[cal], p1[test], y_true[test], y_obs[test])

    pos_rate = float(np.mean(y_obs[cal]))
    eps_cons = cp.conservative_bound(alpha, eps_lo, eps_hi, kind, pos_rate, kappa,
                                     S_cal=cp.softmax_scores(p1[cal]), y_cal_obs=y_obs[cal])
    rows = [
        cp.oracle_conformal(p1[cal], y_true[cal], p1[test], y_true[test], y_obs[test], alpha),
        cp.split_conformal(*args, alpha=alpha, name='naive'),
        cp.noise_corrected_conformal(*args, eps=eps_hat, alpha=alpha, kind=kind, kappa=kappa,
                                     name='proposed'),
        cp.noise_corrected_conformal(*args, eps=eps_cons, alpha=alpha, kind=kind, kappa=kappa,
                                     name='conservative'),
        cp.noise_aware_conformal(*args, eps=eps_hat, alpha=alpha, kind=kind, kappa=kappa,
                                 name='noise_aware'),
        cp.noise_corrected_conformal(*args, eps=eps_true, alpha=alpha, kind=kind, kappa=kappa,
                                     name='oracle_eps'),
    ]
    df = pd.DataFrame([r.__dict__ for r in rows])
    df['alpha_nominal'] = alpha
    df['coverage_gap'] = df['coverage_true'] - (1.0 - alpha)
    df['eps_true'] = eps_true
    df['eps_hat'] = eps_hat
    df['eps_lo'] = eps_lo
    df['eps_hi'] = eps_hi
    df['eps_conservative'] = eps_cons
    return df


def sensitivity_analysis(p1: np.ndarray, y_obs: np.ndarray, y_true: np.ndarray,
                         folds: np.ndarray, eps_lo: float, eps_hi: float,
                         alpha: float = 0.1, kind: str = 'SYM', kappa: float = 1.0,
                         n_grid: int = 11, seed: int = 0) -> pd.DataFrame:
    """Покриття та розмір множин для всього діапазону [ε̂lo, ε̂hi] (п. 2.3.7)."""
    cal, test = _split_cal_test(len(y_obs), folds, seed)
    rows = []
    for e in np.linspace(max(eps_lo, 0.0), max(eps_hi, 0.0), n_grid):
        r = cp.noise_corrected_conformal(p1[cal], y_obs[cal], p1[test], y_true[test],
                                         y_obs[test], eps=float(e), alpha=alpha, kind=kind,
                                         kappa=kappa, name=f'eps={e:.3f}')
        rows.append({'eps_plugin': float(e), **r.__dict__,
                     'coverage_gap': r.coverage_true - (1.0 - alpha)})
    return pd.DataFrame(rows)
