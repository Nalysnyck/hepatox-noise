"""Метрики базового рівня та показники калібрування (п. 2.2.4, блоки 1 і 5 у п. 2.3.2)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, matthews_corrcoef, roc_auc_score)

EPS = 1e-9


def safe(fn, *a, default: float = float('nan'), **kw) -> float:
    try:
        v = fn(*a, **kw)
        return float(v) if np.isfinite(v) else default
    except Exception:
        return default


def classification_metrics(y: np.ndarray, p: np.ndarray, prefix: str = '') -> dict[str, float]:
    """AUROC, AUPRC, збалансована точність, MCC (п. 2.2.4)."""
    yhat = (p >= 0.5).astype(int)
    out = {
        'auroc': safe(roc_auc_score, y, p, default=0.5),
        'auprc': safe(average_precision_score, y, p, default=float(np.mean(y))),
        'bacc': safe(balanced_accuracy_score, y, yhat, default=0.5),
        'mcc': safe(matthews_corrcoef, y, yhat, default=0.0),
        'acc': float((yhat == y).mean()),
        'logloss': float(-(y * np.log(np.clip(p, EPS, 1)) +
                           (1 - y) * np.log(np.clip(1 - p, EPS, 1))).mean()),
        'brier': safe(brier_score_loss, y, np.clip(p, 0, 1), default=0.25),
    }
    return {f'{prefix}{k}': v for k, v in out.items()}


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Очікувана похибка калібрування (ECE) [27]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        total += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(total)


def mce(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Максимальна похибка калібрування."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    worst = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= 5:
            worst = max(worst, abs(float(y[m].mean()) - float(p[m].mean())))
    return float(worst)


def calibration_curve_fit(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Нахил та зсув логістичної перекалібрувальної прямої (Platt scaling).

    За наявності шуму розмітки нахил систематично зменшується (модель «переконфіденційна»
    щодо спостережуваних міток), тому величина відхилення нахилу від 1 сама є ознакою.
    """
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float('nan'), float('nan')
    try:
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(z, y)
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except Exception:
        return float('nan'), float('nan')


def calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10,
                        prefix: str = '') -> dict[str, float]:
    slope, intercept = calibration_curve_fit(y, p)
    out = {'ece': ece(y, p, n_bins), 'mce': mce(y, p, n_bins),
           'cal_slope': slope, 'cal_intercept': intercept,
           'cal_slope_dev': abs(slope - 1.0) if np.isfinite(slope) else float('nan'),
           'mean_conf': float(np.maximum(p, 1 - p).mean())}
    return {f'{prefix}{k}': v for k, v in out.items()}


def bce_per_example(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
