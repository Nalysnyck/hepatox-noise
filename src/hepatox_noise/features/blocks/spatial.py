"""Шостий блок ознак: просторова узгодженість у хімічному просторі (п. 2.3.2).

Ключовий блок для розрізнення структурованого шуму: локальна узгодженість мітки
з мітками найближчих сусідів та індекс просторової автокореляції залишків
прогнозу (аналог статистики Морана).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def knn_indices(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Індекси та подібності k найближчих сусідів (без самого прикладу)."""
    n = S.shape[0]
    Sx = S.copy()
    np.fill_diagonal(Sx, -1.0)
    k = min(k, n - 1)
    nn = np.argpartition(-Sx, k - 1, axis=1)[:, :k]
    sims = np.take_along_axis(Sx, nn, axis=1)
    order = np.argsort(-sims, axis=1)
    return np.take_along_axis(nn, order, axis=1), np.take_along_axis(sims, order, axis=1)


def local_label_agreement(y: np.ndarray, nn: np.ndarray, sims: np.ndarray,
                          weighted: bool = True) -> np.ndarray:
    """Частка найближчих сусідів, чия мітка збігається з міткою самої сполуки."""
    same = (y[nn] == y[:, None]).astype(float)
    if not weighted:
        return same.mean(axis=1)
    w = np.clip(sims, 0.0, None) + EPS
    return (same * w).sum(axis=1) / w.sum(axis=1)


def morans_i(values: np.ndarray, S: np.ndarray, nn: np.ndarray | None = None,
             sims: np.ndarray | None = None) -> float:
    """Індекс просторової автокореляції Морана для значень на графі подібності.

    I = (n / W) * (Σ_ij w_ij (x_i - x̄)(x_j - x̄)) / Σ_i (x_i - x̄)^2.
    Вага w_ij — подібність Танімото, обмежена k найближчими сусідами (розріджений граф).
    Високе I для залишків прогнозу означає, що помилки зосереджені в певних
    ділянках хімічного простору — пряма сигнатура структурованого шуму.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    xc = x - x.mean()
    denom = (xc ** 2).sum()
    if denom < EPS or n < 3:
        return 0.0
    if nn is None:
        W = S.copy().astype(float)
        np.fill_diagonal(W, 0.0)
        num = float(xc @ W @ xc)
        Wsum = float(W.sum())
    else:
        w = np.clip(sims, 0.0, None).astype(float)
        num = float((w * xc[:, None] * xc[nn]).sum())
        Wsum = float(w.sum())
    if Wsum < EPS:
        return 0.0
    return float((n / Wsum) * num / denom)


def bimodality_coefficient(x: np.ndarray) -> float:
    """Коефіцієнт бімодальності Сарла: (g^2 + 1) / k. Значення > 5/9 вказує на бімодальність."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4 or x.std() < EPS:
        return 0.0
    from scipy.stats import kurtosis, skew

    g = skew(x)
    k = kurtosis(x, fisher=False)
    return float((g ** 2 + 1.0) / max(k, EPS))


def spatial_features(y: np.ndarray, p_ens: np.ndarray, S: np.ndarray, k: int = 10,
                     prefix: str = 'sp_') -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Ознаки блоку 6 на рівні набору + відповідні ознаки рівня прикладу."""
    nn, sims = knn_indices(S, k)
    agree = local_label_agreement(y, nn, sims)
    resid = y.astype(float) - np.asarray(p_ens, dtype=float)
    abs_resid = np.abs(resid)

    feats = {
        f'{prefix}agree_mean': float(agree.mean()),
        f'{prefix}agree_std': float(agree.std()),
        f'{prefix}agree_p10': float(np.percentile(agree, 10)),
        f'{prefix}agree_p90': float(np.percentile(agree, 90)),
        f'{prefix}agree_low_frac': float((agree < 0.5).mean()),
        f'{prefix}agree_bimodality': bimodality_coefficient(agree),
        f'{prefix}moran_resid': morans_i(resid, S, nn, sims),
        f'{prefix}moran_abs_resid': morans_i(abs_resid, S, nn, sims),
        f'{prefix}moran_label': morans_i(y.astype(float), S, nn, sims),
        f'{prefix}mean_sim': float((S.sum() - np.trace(S)) / max(len(y) * (len(y) - 1), 1)),
        f'{prefix}mean_nn_sim': float(sims.mean()),
    }
    # автокореляція залишків усередині кластерів високої подібності
    hi = sims[:, 0] > 0.6
    feats[f'{prefix}moran_resid_dense'] = (morans_i(resid[hi], S[np.ix_(hi, hi)])
                                           if hi.sum() > 10 else 0.0)
    inst = {'local_agreement': agree, 'nn_sim_top': sims[:, 0], 'abs_resid': abs_resid}
    return feats, inst
