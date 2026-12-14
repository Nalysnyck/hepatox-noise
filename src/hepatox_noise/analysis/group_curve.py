"""Крива навчання за **кількістю базових наборів**, а не за кількістю прикладів.

Дві цілі п. 2.1.7 лишаються недосягнутими: R²(ε̂) = 0,75 проти 0,85 і
збалансована точність класифікації типу 0,71 проти 0,75. Перш ніж шукати кращу
модель, треба з'ясувати, чи модель узагалі є вузьким місцем.

Для задачі «оцінити шум у **новому** наборі» значення має не те, скільки
мета-прикладів у вибірці, а скільки в ній **незалежних наборів**: саме між
наборами проходить межа узагальнення. Тому крива будується за числом
навчальних груп: для кожного k беруться випадкові підмножини з k наборів,
модель навчається на них і перевіряється на відкладеному наборі, що не входить
до жодної.

Як читати результат. Якщо до найбільшого доступного k крива ще помітно
зростає, обмежує **кількість наборів**, і найкорисніше вкладення — нові
джерела даних, а не нова архітектура. Якщо крива вийшла на полицю, межа в
методі, і тоді має сенс працювати над ознаками чи моделлю.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Cfg
from ..evaluation import metrics as ev
from ..features import selection as ft
from ..models import meta as mo
from ..evaluation import schemes as sp


def run_curve(cfg: Cfg, meta: pd.DataFrame, overlap: pd.DataFrame | None,
              arch: str = 'qrf', scheme: str = 'lodo_oe',
              max_overlap: float = 0.25, repeats: int = 5,
              max_features: int = 120, seed: int = 0) -> pd.DataFrame:
    """Для кожного k і кожного відкладеного набору — метрики на k навчальних групах."""
    df = ft.drop_clean(meta)
    cand = ft.candidate_columns(df)
    tgt = ft.targets(df)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for d in sp.splits(df, scheme=scheme, overlap=overlap, max_overlap=max_overlap):
        te = d['test_mask']
        pool = sorted(set(df.loc[d['train_mask'], 'dataset']))
        if len(pool) < 2:
            continue
        ds = df['dataset'].to_numpy()
        for k in range(1, len(pool) + 1):
            # за k = len(pool) підмножина єдина, повторення не мають сенсу
            n_rep = 1 if k == len(pool) else repeats
            for r in range(n_rep):
                chosen = rng.choice(pool, size=k, replace=False)
                tr = np.isin(ds, chosen)
                if tr.sum() < 20 or len(np.unique(tgt['eps'][tr])) < 3:
                    continue
                cols = ft.select_features(df.loc[tr, cand], max_features,
                                          eps=tgt['eps'][tr], types=tgt['type'][tr])
                X = ft.prepare_matrix(df, cols)
                model = mo.META_REGRESSORS[arch](
                    cfg, float(cfg.meta['alpha_lo']), float(cfg.meta['alpha_hi']), seed + r)
                model.fit(X[tr], tgt['eps'][tr])
                lo, mid, hi = model.predict(X[te])
                m = ev.regression_metrics(tgt['eps'][te], lo, mid, hi)

                clf = mo.TypeClassifier(cfg, seed + r).fit(X[tr], tgt['type'][tr])
                from sklearn.metrics import balanced_accuracy_score
                bacc = balanced_accuracy_score(tgt['type'][te], clf.predict(X[te]))

                rows.append({'held_out': d['name'], 'k_groups': k, 'repeat': r,
                             'mae': m['mae'], 'r2': m['r2'], 'picp': m['picp'],
                             'type_bacc': float(bacc)})
    return pd.DataFrame(rows)


def summarize(curve: pd.DataFrame, balanced: bool = True) -> pd.DataFrame:
    """Крива за k: спершу середнє в межах відкладеного набору, тоді між ними.

    `balanced` — брати лише ті k, які доступні **всім** відкладеним наборам.
    Без цього крива оманлива, і це не умоглядна осторога: у першому ж прогоні
    запас навчальних груп виявився різним (8 для клінічних шардів, 7 для
    інструментальних), тому на великих k усереднення йшло вже по іншому складу
    наборів — і крива показувала спад там, де насправді змінився склад, а не
    якість. Кількість відкладених наборів виводиться окремою колонкою саме для
    того, щоб таку підміну було видно.
    """
    if curve.empty:
        return curve
    per = (curve.groupby(['k_groups', 'held_out'])
           [['mae', 'r2', 'picp', 'type_bacc']].mean().reset_index())
    if balanced:
        n_sets = per['held_out'].nunique()
        full = per.groupby('k_groups')['held_out'].nunique()
        per = per[per['k_groups'].isin(full[full == n_sets].index)]
    return (per.groupby('k_groups')
            .agg(наборів=('held_out', 'nunique'), mae=('mae', 'mean'),
                 r2=('r2', 'mean'), picp=('picp', 'mean'),
                 type_bacc=('type_bacc', 'mean'))
            .reset_index())


def marginal_gain(summary: pd.DataFrame, metric: str = 'r2') -> pd.DataFrame:
    """Приріст метрики від додавання ще одного набору.

    Саме ця таблиця відповідає на питання «чи варто шукати нові джерела»:
    приріст на останньому кроці — найкраща наявна оцінка того, що дасть
    наступний набір.
    """
    s = summary.sort_values('k_groups').copy()
    s['приріст'] = s[metric].diff()
    return s[['k_groups', metric, 'приріст']]
