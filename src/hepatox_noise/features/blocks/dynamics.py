"""Третій блок ознак: динаміка навчання (п. 2.3.2).

AUM [14] — площа під відступом; події забування [16]; картографія набору даних [15]
(впевненість та варіабельність); епоха мінімуму валідаційних втрат і подальше їх
зростання — індикатор переходу від узагальнення до запам'ятовування.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def instance_dynamics(traj: np.ndarray, train_mask: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Ознаки рівня прикладу за траєкторіями всіх фолд.

    traj: (n_folds, n_epochs, n) — P(y=1) по всьому набору за епохами;
    train_mask: (n_folds, n) — чи був приклад у навчальній частині цієї фолди.
    Усереднення виконується лише по тих фолдах, де приклад *навчався*, —
    саме для них визначені AUM, забування та картографія.
    """
    n_folds, n_epochs, n = traj.shape
    p = np.clip(traj.astype(np.float32), EPS, 1 - EPS)
    # впевненість у призначеному (спостережуваному) класі
    p_assigned = np.where(y[None, None, :] == 1, p, 1.0 - p)
    margin = 2.0 * p_assigned - 1.0                     # p_assigned - p_other
    correct = p_assigned > 0.5

    aum = margin.mean(axis=1)                           # (n_folds, n)
    confidence = p_assigned.mean(axis=1)
    variability = p_assigned.std(axis=1)
    correctness = correct.mean(axis=1)
    # події забування: перехід «правильно -> неправильно» між сусідніми епохами
    forgetting = (correct[:, :-1, :] & ~correct[:, 1:, :]).sum(axis=1).astype(np.float32)
    first_correct = np.where(correct.any(axis=1),
                             np.argmax(correct, axis=1).astype(np.float32),
                             float(n_epochs))
    never_learned = (~correct.any(axis=1)).astype(np.float32)

    def agg(a: np.ndarray) -> np.ndarray:
        w = train_mask.astype(np.float32)
        s = w.sum(axis=0)
        return np.where(s > 0, (a * w).sum(axis=0) / np.maximum(s, 1), np.nan)

    return {'aum': agg(aum), 'confidence': agg(confidence), 'variability': agg(variability),
            'correctness': agg(correctness), 'forgetting': agg(forgetting),
            'first_correct_epoch': agg(first_correct), 'never_learned': agg(never_learned)}


def dataset_dynamics(dyn: dict[str, np.ndarray], val_loss: np.ndarray,
                     prefix: str) -> dict[str, float]:
    """Агрегація ознак динаміки на рівень набору + характеристики кривої втрат."""
    out: dict[str, float] = {}
    for k, v in dyn.items():
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        out[f'{prefix}{k}_mean'] = float(v.mean())
        out[f'{prefix}{k}_std'] = float(v.std())
        out[f'{prefix}{k}_p10'] = float(np.percentile(v, 10))
        out[f'{prefix}{k}_p90'] = float(np.percentile(v, 90))
    aum = dyn['aum'][np.isfinite(dyn['aum'])]
    if len(aum):
        # частка прикладів із низьким AUM — кандидати на помилкову мітку [14]
        out[f'{prefix}aum_frac_neg'] = float((aum < 0).mean())
        out[f'{prefix}aum_p05'] = float(np.percentile(aum, 5))
    fg = dyn['forgetting'][np.isfinite(dyn['forgetting'])]
    if len(fg):
        out[f'{prefix}forget_frac_nonzero'] = float((fg > 0).mean())
        out[f'{prefix}forget_frac_many'] = float((fg >= 3).mean())

    # крива валідаційних втрат: епоха мінімуму та зростання після неї
    if val_loss is not None and val_loss.size:
        vl = np.asarray(val_loss, dtype=float)              # (n_folds, n_epochs)
        n_ep = vl.shape[1]
        argmin = vl.argmin(axis=1).astype(float)
        vmin = vl.min(axis=1)
        vend = vl[:, -1]
        out[f'{prefix}val_min_epoch_frac'] = float(np.mean(argmin / max(n_ep - 1, 1)))
        out[f'{prefix}val_loss_min'] = float(vmin.mean())
        out[f'{prefix}val_loss_rise'] = float(np.mean(vend - vmin))
        out[f'{prefix}val_loss_rise_rel'] = float(np.mean((vend - vmin) / np.maximum(vmin, EPS)))
    return out
