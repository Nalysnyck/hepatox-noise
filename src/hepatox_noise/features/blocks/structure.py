"""Блоки ознак 7-9: сигнатури окремих типів шуму (ADR-0003).

Наявні шість блоків добре оцінюють *рівень* шуму, але погано розрізняють його
*тип* (збалансована точність 0,700 за цілі 0,75). Причина в тому, що жоден блок
не вимірює прямо ті властивості, якими типи шуму відрізняються за побудовою:

  * **STRUCT** зосереджує помилки в кількох кластерах подібних сполук ->
    втрати мають бути нерівномірно розподілені *між кластерами*;
  * **ASYM** спотворює один клас частіше -> втрати мають бути асиметричними
    *між класами*;
  * **IDN** зосереджує помилки біля межі класів -> високі втрати мають
    збігатися з високою невизначеністю ансамблю, а «впевнених помилок» має
    бути мало;
  * **SYM** не має жодної з цих властивостей і є опорним випадком.

Усі ознаки обчислюються лише зі спостережуваних міток, виходів ансамблю та
кластеризації хімічного простору. Кластеризація не використовує мітки, тому
доступна і для реального набору (п. 2.2.3).
"""
from __future__ import annotations

import numpy as np

from ...core.metrics import bce_per_example

EPS = 1e-9


def _gini(x: np.ndarray) -> float:
    """Коефіцієнт Джіні невід'ємних значень: 0 — рівномірно, 1 — усе в одному."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    x = np.clip(x - x.min(), 0, None) if x.min() < 0 else x
    s = x.sum()
    if s < EPS:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    return float((2.0 * np.arange(1, n + 1) - n - 1).dot(xs) / (n * s))


# ------------------------------------------ блок 7: концентрація втрат за кластерами

def cluster_concentration_block(y: np.ndarray, oof: dict[str, np.ndarray],
                                clusters: np.ndarray, seed: int = 0,
                                n_perm: int = 200, min_size: int = 5,
                                prefix: str = 'cl_') -> dict[str, float]:
    """Наскільки нерівномірно втрати розподілені між кластерами подібних сполук.

    Головна сигнатура структурованого шуму. Перестановний тест відповідає на
    питання, чи спостережувана нерівномірність перевищує ту, що виникає від
    випадкового розкидання тих самих втрат по тих самих кластерах.
    """
    ens = np.column_stack(list(oof.values())).mean(axis=1)
    L = bce_per_example(y, ens)
    cl = np.asarray(clusters)
    out: dict[str, float] = {}

    uniq, counts = np.unique(cl, return_counts=True)
    big = uniq[counts >= min_size]
    if len(big) < 3:
        return {f'{prefix}{k}': 0.0 for k in
                ('gini', 'top5_share', 'perm_z', 'icc', 'max_mean_ratio',
                 'n_big_clusters', 'frac_in_big')}

    means = np.array([L[cl == c].mean() for c in big])
    sizes = np.array([(cl == c).sum() for c in big], dtype=float)

    # частка сукупних втрат, що припадає на 5 % найгірших кластерів
    order = np.argsort(-means)
    k5 = max(1, int(round(0.05 * len(big))))
    tot = float((means * sizes).sum())
    out[f'{prefix}top5_share'] = float((means[order[:k5]] * sizes[order[:k5]]).sum()
                                       / (tot + EPS))
    out[f'{prefix}gini'] = _gini(means)
    out[f'{prefix}max_mean_ratio'] = float(means.max() / (L.mean() + EPS))

    # частка дисперсії втрат, що пояснюється належністю до кластера (ICC)
    in_big = np.isin(cl, big)
    grand = L[in_big].mean()
    ss_between = float((sizes * (means - grand) ** 2).sum())
    ss_total = float(((L[in_big] - grand) ** 2).sum())
    out[f'{prefix}icc'] = float(ss_between / (ss_total + EPS))

    # перестановний тест: розкидаємо ті самі втрати по тій самій структурі кластерів
    rng = np.random.default_rng(seed)
    idx = np.where(in_big)[0]
    cl_big = cl[idx]
    Lb = L[idx]
    stat = out[f'{prefix}gini']
    null = np.empty(n_perm)
    for b in range(n_perm):
        Lp = rng.permutation(Lb)
        null[b] = _gini(np.array([Lp[cl_big == c].mean() for c in big]))
    sd = null.std()
    out[f'{prefix}perm_z'] = float((stat - null.mean()) / (sd + EPS))
    out[f'{prefix}n_big_clusters'] = float(len(big))
    out[f'{prefix}frac_in_big'] = float(in_big.mean())
    return out


# --------------------------------------------------- блок 8: класова асиметрія

def asymmetry_block(y: np.ndarray, oof: dict[str, np.ndarray],
                    prefix: str = 'as_') -> dict[str, float]:
    """Асиметрія поведінки ансамблю між класами — сигнатура спрямованого шуму.

    Частка позитивного класу як ознака заблокована (п. 2.3.1), бо дає тривіальний
    обхідний шлях. Тут вимірюється не баланс, а **асиметрія втрат і помилок**:
    спрямований шум спотворює переважно один клас, тому саме для цього класу
    ансамбль дає систематично вищі втрати і більше незгод.
    """
    out: dict[str, float] = {}
    pos, neg = y == 1, y == 0
    if pos.sum() < 5 or neg.sum() < 5:
        return {f'{prefix}{k}': 0.0 for k in
                ('loss_ratio', 'loss_diff_norm', 'tail_pos_share', 'err_ratio',
                 'conf_gap', 'resid_skew_diff')}

    ens = np.column_stack(list(oof.values())).mean(axis=1)
    L = bce_per_example(y, ens)
    lp, ln = float(L[pos].mean()), float(L[neg].mean())
    out[f'{prefix}loss_ratio'] = float(lp / (ln + EPS))
    out[f'{prefix}loss_diff_norm'] = float((lp - ln) / (L.mean() + EPS))

    # склад хвоста найбільших втрат: при спрямованому шумі він перекошений
    thr = np.percentile(L, 90)
    tail = L >= thr
    out[f'{prefix}tail_pos_share'] = float(y[tail].mean()) if tail.any() else 0.0

    # частоти помилок на класах за порогом 0,5
    fp = float((ens[neg] >= 0.5).mean())
    fn = float((ens[pos] < 0.5).mean())
    out[f'{prefix}err_ratio'] = float(fn / (fp + EPS))

    # розрив середньої впевненості між класами
    out[f'{prefix}conf_gap'] = float(np.abs(ens[pos].mean() - (1.0 - ens[neg].mean())))

    from scipy.stats import skew
    resid = y.astype(float) - ens
    sp = float(skew(resid[pos])) if resid[pos].std() > EPS else 0.0
    sn = float(skew(resid[neg])) if resid[neg].std() > EPS else 0.0
    out[f'{prefix}resid_skew_diff'] = sp - sn
    return out


# ------------------------------------- блок 9: впевнені помилки (сигнатура IDN)

def confident_error_block(y: np.ndarray, oof: dict[str, np.ndarray],
                          prefix: str = 'ce_') -> dict[str, float]:
    """Чи збігаються великі втрати з невизначеністю ансамблю.

    Шум, залежний від прикладу, зосереджений біля межі класів: зіпсовані мітки
    припадають на сполуки, щодо яких ансамбль і так не впевнений. Симетричний шум
    псує мітки незалежно від складності, тому створює «впевнені помилки» —
    приклади, де ансамбль одностайний і впевнений, а мітка все одно протилежна.
    Частка таких помилок розрізняє ці два режими.
    """
    P = np.column_stack(list(oof.values()))
    ens = P.mean(axis=1)
    unc = 0.5 - np.abs(ens - 0.5)            # невизначеність: максимум на межі
    var = P.var(axis=1)
    L = bce_per_example(y, ens)
    out: dict[str, float] = {}

    # кореляція втрат із невизначеністю (Спірмен — стійкіший до викидів)
    from scipy.stats import spearmanr
    for name, v in (('unc', unc), ('var', var)):
        if L.std() > EPS and v.std() > EPS:
            r = spearmanr(L, v).statistic
            out[f'{prefix}loss_{name}_rho'] = float(r) if np.isfinite(r) else 0.0
        else:
            out[f'{prefix}loss_{name}_rho'] = 0.0

    # впевнені помилки: ансамбль упевнений (p далеко від 0,5) і помиляється
    for t in (0.1, 0.2):
        confident = (ens < t) | (ens > 1 - t)
        wrong = (ens >= 0.5).astype(int) != y
        out[f'{prefix}conf{int(t * 100)}_err_frac'] = float((confident & wrong).mean())
        out[f'{prefix}conf{int(t * 100)}_err_share'] = float(
            (confident & wrong).sum() / max(wrong.sum(), 1))

    # розподіл невизначеності серед прикладів із найбільшими втратами
    thr = np.percentile(L, 90)
    tail = L >= thr
    out[f'{prefix}tail_unc_mean'] = float(unc[tail].mean()) if tail.any() else 0.0
    out[f'{prefix}tail_unc_lift'] = float(unc[tail].mean() / (unc.mean() + EPS)) \
        if tail.any() else 0.0
    out[f'{prefix}tail_var_lift'] = float(var[tail].mean() / (var.mean() + EPS)) \
        if tail.any() else 0.0
    return out
