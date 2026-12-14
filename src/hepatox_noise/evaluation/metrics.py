"""Метрики мета-рівня (п. 2.1.7, п. 2.2.4)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score, roc_auc_score

TARGETS = {
    'mae': ('<=', 0.05),
    'r2': ('>=', 0.85),
    'picp': ('range', (0.88, 0.93)),
    'type_bacc': ('>=', 0.75),
    'type_macro_f1': ('>=', 0.70),
    'instance_auroc': ('>=', 0.80),
}


def regression_metrics(y: np.ndarray, lo: np.ndarray, mid: np.ndarray,
                       hi: np.ndarray) -> dict[str, float]:
    """MAE, R², PICP та MPIW (п. 2.1.7)."""
    y = np.asarray(y, dtype=float)
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    return {
        'mae': float(np.mean(np.abs(y - mid))),
        'rmse': float(np.sqrt(np.mean((y - mid) ** 2))),
        'r2': float(r2_score(y, mid)) if len(np.unique(y)) > 1 else float('nan'),
        'bias': float(np.mean(mid - y)),
        'picp': float(cover.mean()),
        'mpiw': float(np.mean(width)),
        'mpiw_norm': float(np.mean(width) / (y.max() - y.min() + 1e-9)),
        'n': int(len(y)),
    }


def type_metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None,
                 classes: np.ndarray | None = None) -> dict[str, float]:
    out = {
        'type_bacc': float(balanced_accuracy_score(y, pred)),
        'type_macro_f1': float(f1_score(y, pred, average='macro')),
        'type_acc': float(np.mean(np.asarray(y) == np.asarray(pred))),
    }
    if proba is not None and classes is not None and len(np.unique(y)) > 1:
        try:
            out['type_auroc_ovr'] = float(roc_auc_score(y, proba, multi_class='ovr',
                                                        average='macro', labels=list(classes)))
        except Exception:
            pass
    return out


def check_targets(metrics: dict[str, float]) -> dict[str, dict]:
    """Порівняння досягнутих значень із цільовими з п. 2.1.7."""
    out: dict[str, dict] = {}
    for k, (op, target) in TARGETS.items():
        if k not in metrics or not np.isfinite(metrics[k]):
            continue
        v = metrics[k]
        if op == '<=':
            ok = v <= target
        elif op == '>=':
            ok = v >= target
        else:
            ok = target[0] <= v <= target[1]
        out[k] = {'value': round(float(v), 4), 'target': target, 'op': op, 'met': bool(ok)}
    return out


def interval_diagnostics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    """Деталізація покриття: окремо знизу та зверху (діагностика асиметрії інтервалу)."""
    y = np.asarray(y, dtype=float)
    return {'miss_low': float(np.mean(y < lo)), 'miss_high': float(np.mean(y > hi)),
            'width_std': float(np.std(hi - lo))}


# ------------------------------------- порівняння архітектур із поправкою на множинність

def holm_correction(pvalues: list[float]) -> list[float]:
    """Поправка Голма-Бонферроні: впорядкована, рівномірно потужніша за Бонферроні.

    Повертає скориговані p-значення в початковому порядку.
    """
    import numpy as np

    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def compare_architectures(metrics, metric: str = 'mae', alpha: float = 0.05):
    """Попарне порівняння архітектур метамоделі з поправкою на множинність.

    Незалежною одиницею спостереження є **розбиття** (відкладений набір), а не
    окремий мета-приклад: мета-приклади одного набору сильно залежні. Тому
    порівняння парне за розбиттями, і кількість спостережень дорівнює кількості
    розбиттів, а не рядків.

    Використовується критерій знакових рангів Вілкоксона — непараметричний, бо
    розподіл похибок за кількома розбиттями не наближається нормальним, а самих
    розбиттів мало. P-значення коригуються методом Голма: без поправки
    порівняння чотирьох архітектур дає шість тестів, і ймовірність хибного
    висновку помітно перевищує заявлений рівень.
    """
    import itertools

    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    df = metrics[metrics['arch'] != 'type_clf']
    df = df[df[metric].notna()]
    if 'scheme' in df.columns and df['scheme'].nunique() > 1:
        # порівняння проводиться в межах однієї схеми перевірки
        scheme = next((s for s in ('lodo_oe', 'losfo', 'lodo')
                       if s in set(df['scheme'])), None)
        if scheme:
            df = df[df['scheme'] == scheme]

    wide = df.pivot_table(index='held_out', columns='arch', values=metric)
    archs = [a for a in wide.columns if wide[a].notna().sum() >= 3]
    rows, pvals = [], []
    for a, b in itertools.combinations(archs, 2):
        sub = wide[[a, b]].dropna()
        if len(sub) < 3:
            continue
        d = sub[a].to_numpy() - sub[b].to_numpy()
        if np.allclose(d, 0):
            p = 1.0
        else:
            try:
                p = float(wilcoxon(sub[a], sub[b]).pvalue)
            except ValueError:
                p = 1.0
        rows.append({'arch_a': a, 'arch_b': b, 'n_splits': int(len(sub)),
                     f'mean_{metric}_a': float(sub[a].mean()),
                     f'mean_{metric}_b': float(sub[b].mean()),
                     'median_diff': float(np.median(d)), 'p_raw': p})
        pvals.append(p)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out['p_holm'] = holm_correction(pvals)
    out['significant'] = out['p_holm'] < alpha
    return out.sort_values('p_holm')
