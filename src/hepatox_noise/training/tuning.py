"""Вкладений підбір гіперпараметрів метамоделі (закриває п. 10.1 наукового аудиту).

**Проблема.** Гіперпараметри метамоделі (`src/configs/components/meta.yaml`) були
задані вручну й однаково для всіх розбиттів. Якщо їх підбирати, дивлячись на
метрики зовнішньої перевірки, оцінка узагальнення стає оптимістично зміщеною —
тією самою вадою, яку ADR-0004 виявив у схемі leave-one-dataset-out, лише на
іншому рівні. Якщо не підбирати зовсім, порівняння архітектур несправедливе:
кожна з чотирьох архітектур чутлива до своїх параметрів по-різному, і
результат порівняння може відображати вдалість ручного вибору, а не властивості
архітектури.

**Розв'язання.** Підбір виконується у **внутрішньому** циклі, цілком усередині
навчальної частини кожного зовнішнього розбиття. Зовнішня тестова частина не
бере участі ні у відборі ознак, ні в підборі параметрів.

**Внутрішнє розбиття — за наборами, а не за рядками.** Мета-приклади того самого
базового набору сильно залежні (спільні сполуки, спільний еталонний профіль z₀),
тому внутрішнє розбиття групується за `dataset`: інакше підбір оптимізував би
параметри під відтворення сусідніх копій того самого набору, а не під
узагальнення на новий набір.

**Критерій відбору.** Той самий, що й для вибору архітектури (п. 2.2.2): MAE
точкової оцінки та відповідність покриття номіналу. Параметри впорядковуються за
сумою MAE та штрафу за відхилення покриття, бо інтервал, який покриває істинне
значення значно рідше за номінал, не є придатним незалежно від точності точкової
оцінки.
"""
from __future__ import annotations

import copy as _copy

import numpy as np
import pandas as pd

from ..core import Cfg
from ..evaluation import metrics as ev
from ..models.meta import META_REGRESSORS, ConformalizedQuantile, TypeClassifier

# Сітки підбору. Свідомо малі: обсяг мета-вибірки — порядку 10^3 прикладів, а
# внутрішній цикл виконується для кожного зовнішнього розбиття кожної
# архітектури, тому широка сітка коштувала б годин без надії на виграш.
GRIDS: dict[str, list[dict]] = {
    'lgbm_quantile': [
        {},
        {'num_leaves': 7, 'min_child_samples': 20},
        {'num_leaves': 31, 'learning_rate': 0.03},
        {'n_estimators': 250, 'learning_rate': 0.1},
        {'reg_lambda': 10.0, 'colsample_bytree': 0.5},
    ],
    'qrf': [
        {},
        {'min_samples_leaf': 2},
        {'min_samples_leaf': 10},
        {'n_estimators': 1000, 'min_samples_leaf': 5},
    ],
    'mlp_pinball': [
        {},
        {'hidden': [64, 32], 'weight_decay': 0.001},
        {'hidden': [256, 128], 'epochs': 600},
        {'lr': 0.001, 'epochs': 800},
    ],
    'cqr': [
        {},
        {'num_leaves': 7, 'min_child_samples': 20},
        {'num_leaves': 31, 'learning_rate': 0.03},
        {'reg_lambda': 10.0, 'colsample_bytree': 0.5},
    ],
}

# Блок конфігурації, параметри якого перевизначає сітка кожної архітектури.
CFG_BLOCK = {'lgbm_quantile': 'lgbm', 'qrf': 'qrf', 'mlp_pinball': 'mlp', 'cqr': 'lgbm'}


def with_overrides(cfg: Cfg, arch: str, overrides: dict) -> Cfg:
    """Копія конфігурації з перевизначеними параметрами блоку архітектури."""
    if not overrides:
        return cfg
    c = _copy.deepcopy(cfg)
    block = CFG_BLOCK[arch]
    # Присвоювати треба через індексацію: `Cfg.__getattr__` повертає **нову**
    # обгортку над вкладеним словником, тому запис у `c.meta[...]` губиться.
    merged = dict(c['meta'][block])
    merged.update(overrides)
    c['meta'][block] = merged
    return c


def inner_splits(groups: np.ndarray, max_folds: int = 4,
                 seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Внутрішні розбиття навчальної частини, згруповані за базовим набором.

    Набори розкладаються по фолдах так, щоб жоден набір не траплявся і в
    навчальній, і в перевірочній частині внутрішнього циклу.
    """
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    k = int(min(max_folds, len(uniq)))
    buckets: list[list] = [[] for _ in range(k)]
    for i, g in enumerate(order):
        buckets[i % k].append(g)

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for b in buckets:
        if not b:
            continue
        va = np.isin(groups, b)
        tr = ~va
        if tr.sum() == 0 or va.sum() == 0:
            continue
        out.append((tr, va))
    return out


def _score(y: np.ndarray, lo: np.ndarray, mid: np.ndarray, hi: np.ndarray,
           nominal: float = 0.90, picp_weight: float = 0.5) -> float:
    """Критерій відбору: MAE зі штрафом за відхилення покриття від номіналу.

    Що менше, то краще. Вага штрафу підібрана так, щоб провал покриття на
    0,1 (наприклад 0,80 замість 0,90) важив стільно ж, скільки похибка точкової
    оцінки 0,05 — тобто стільки ж, скільки вся цільова межа MAE з п. 2.1.7.
    """
    m = ev.regression_metrics(y, lo, mid, hi)
    return float(m['mae'] + picp_weight * abs(m['picp'] - nominal))


def tune_regressor(arch: str, cfg: Cfg, X: np.ndarray, y: np.ndarray,
                   groups: np.ndarray, seed: int = 0,
                   max_folds: int = 4) -> tuple[dict, pd.DataFrame]:
    """Підбір параметрів регресора у внутрішньому циклі навчальної частини.

    Повертає (найкращі перевизначення, таблиця всіх спроб). За неможливості
    внутрішнього розбиття (менше двох наборів у навчальній частині) повертає
    порожні перевизначення, тобто параметри з конфігурації.
    """
    grid = GRIDS.get(arch) or [{}]
    folds = inner_splits(groups, max_folds=max_folds, seed=seed)
    if not folds or len(grid) <= 1:
        return {}, pd.DataFrame()

    rows: list[dict] = []
    for gi, overrides in enumerate(grid):
        c = with_overrides(cfg, arch, overrides)
        scores: list[float] = []
        for tr, va in folds:
            if len(np.unique(y[tr])) < 2:
                continue
            model = META_REGRESSORS[arch](c, float(c.meta['alpha_lo']),
                                          float(c.meta['alpha_hi']), seed)
            try:
                if isinstance(model, ConformalizedQuantile):
                    model.fit(X[tr], y[tr], groups=groups[tr])
                else:
                    model.fit(X[tr], y[tr])
                lo, mid, hi = model.predict(X[va])
                scores.append(_score(y[va], lo, mid, hi))
            except Exception:
                continue
        if not scores:
            continue
        rows.append({'arch': arch, 'candidate': gi, 'overrides': str(overrides),
                     'score': float(np.mean(scores)), 'n_inner_folds': len(scores)})

    tries = pd.DataFrame(rows)
    if tries.empty:
        return {}, tries
    best = int(tries.sort_values('score').iloc[0]['candidate'])
    return dict(grid[best]), tries


def tune_type_classifier(cfg: Cfg, X: np.ndarray, types: np.ndarray,
                         groups: np.ndarray, seed: int = 0,
                         max_folds: int = 4) -> tuple[dict, pd.DataFrame]:
    """Підбір параметрів класифікатора типу шуму за збалансованою точністю (п. 2.1.7)."""
    grid = GRIDS['lgbm_quantile']
    folds = inner_splits(groups, max_folds=max_folds, seed=seed)
    if not folds:
        return {}, pd.DataFrame()

    rows: list[dict] = []
    for gi, overrides in enumerate(grid):
        c = with_overrides(cfg, 'lgbm_quantile', overrides)
        scores: list[float] = []
        for tr, va in folds:
            if len(np.unique(types[tr])) < 2:
                continue
            try:
                clf = TypeClassifier(c, seed).fit(X[tr], types[tr])
                m = ev.type_metrics(types[va], clf.predict(X[va]))
                scores.append(float(m['type_bacc']))
            except Exception:
                continue
        if not scores:
            continue
        rows.append({'arch': 'type_clf', 'candidate': gi, 'overrides': str(overrides),
                     'score': float(np.mean(scores)), 'n_inner_folds': len(scores)})

    tries = pd.DataFrame(rows)
    if tries.empty:
        return {}, tries
    # для класифікатора критерій максимізується
    best = int(tries.sort_values('score', ascending=False).iloc[0]['candidate'])
    return dict(grid[best]), tries
