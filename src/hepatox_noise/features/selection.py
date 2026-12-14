"""Підготовка вектора ознак мета-рівня.

Оператор поведінкової характеризації (п. 2.3.2) обчислює 271 сирий показник
(виміряно на поточній мета-таблиці; 270 із них придатні як кандидати —
відносні rel_* та дескриптори набору ds_*). Проєктна розмірність підсумкового вектора — 90-120 (п. 2.3.2), тому
застосовується детермінований відбір: вилучаються майже константні ознаки та
ознаки, що дублюють уже відібрані (|кореляція| > порога). Відбір виконується
*лише на навчальній частині* мета-вибірки, тож не порушує схему leave-one-dataset-out.

Для метамоделі використовуються відносні ознаки rel_* (нормовані за (2.1)) та
абсолютні дескриптори набору ds_*. Сирі абсолютні ознаки abs_* зберігаються в
таблиці мета-прикладів лише для аналізу і в навчанні не беруть участі — інакше
метамодель вивчила б «складність набору» замість рівня шуму (п. 2.1.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = ('eps_actual', 'eps_nominal', 'noise_type')
META_INFO = ('uid', 'dataset', 'repeat', 'seed', 'kappa', 'n', 'delta_pos_rate', 'elapsed_s')

# ознаки, недоступні для реального набору або такі, що дають тривіальний
# «обхідний шлях» для класифікатора типу шуму (п. 2.3.1)
BLOCKLIST = ('ds_pos_rate',)


def candidate_columns(df: pd.DataFrame, use_abs: bool = False) -> list[str]:
    cols = [c for c in df.columns if c.startswith('rel_') or c.startswith('ds_')]
    if use_abs:
        cols += [c for c in df.columns if c.startswith('abs_')]
    return [c for c in cols if c not in BLOCKLIST and not c.startswith('struct_')]


def absolute_columns(df: pd.DataFrame) -> list[str]:
    """Ознаки для етапу 1 двоетапної процедури (п. 2.3.6): *ненормовані*.

    Етап 1 застосовується до реального набору, для якого еталонний профіль z₀ ще
    невідомий, тому нормування (2.1) неможливе. Використовуються абсолютні
    поведінкові ознаки разом із характеристиками набору (log n, середня
    внутрішньонаборна подібність), як передбачено п. 2.3.6.
    """
    cols = [c for c in df.columns if c.startswith('abs_') or c.startswith('ds_')]
    blocked = set(BLOCKLIST) | {f'abs_{b}' for b in BLOCKLIST}
    return [c for c in cols if c not in blocked]


def _relevance(Xn: pd.DataFrame, eps: np.ndarray | None,
               types: np.ndarray | None) -> pd.Series:
    """Ранг релевантності ознаки до двох цільових змінних мета-рівня.

    |ранговий коефіцієнт кореляції Спірмена| з рівнем шуму та F-статистика
    однофакторного дисперсійного аналізу за типом шуму. Обидві величини
    обчислюються лише на навчальній частині розбиття, тому не створюють
    оптимістичного зміщення оцінки leave-one-dataset-out.
    """
    from scipy.stats import f_oneway, rankdata

    score = pd.Series(0.0, index=Xn.columns)
    parts = 0
    if eps is not None and len(np.unique(eps)) > 2:
        R = np.apply_along_axis(rankdata, 0, Xn.to_numpy())
        re = rankdata(eps)
        rc = np.array([abs(np.corrcoef(R[:, j], re)[0, 1]) if R[:, j].std() > 0 else 0.0
                       for j in range(R.shape[1])])
        score += pd.Series(np.nan_to_num(rc), index=Xn.columns).rank()
        parts += 1
    if types is not None and len(np.unique(types)) > 1:
        groups = [Xn.to_numpy()[types == t] for t in np.unique(types)]
        with np.errstate(all='ignore'):
            F, _ = f_oneway(*groups)
        score += pd.Series(np.nan_to_num(np.asarray(F, dtype=float)), index=Xn.columns).rank()
        parts += 1
    return score if parts else Xn.var(axis=0)


def select_features(X: pd.DataFrame, max_features: int = 120, var_eps: float = 1e-8,
                    corr_threshold: float = 0.98, eps: np.ndarray | None = None,
                    types: np.ndarray | None = None) -> list[str]:
    """Відбір ознак: фільтр дисперсії -> ранг релевантності -> декорелювання."""
    Xn = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    var = Xn.var(axis=0)
    keep = [c for c in Xn.columns if var[c] > var_eps]
    rel = _relevance(Xn[keep], eps, types)
    keep.sort(key=lambda c: -float(rel.get(c, 0.0)))
    Z = Xn[keep]
    Zs = (Z - Z.mean()) / (Z.std().replace(0, 1))
    C = np.abs(np.corrcoef(Zs.values, rowvar=False))
    C = np.nan_to_num(C)
    selected: list[int] = []
    for i in range(len(keep)):
        if all(C[i, j] <= corr_threshold for j in selected):
            selected.append(i)
        if len(selected) >= max_features:
            break
    return [keep[i] for i in selected]


def prepare_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df.reindex(columns=cols).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.to_numpy(dtype=np.float64)


def targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {'eps': df['eps_actual'].to_numpy(dtype=float),
            'type': df['noise_type'].to_numpy(dtype=object)}


def drop_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Еталонні (чисті) копії не є мета-прикладами: вони задають профіль z₀."""
    return df[df['noise_type'] != 'CLEAN'].reset_index(drop=True)
