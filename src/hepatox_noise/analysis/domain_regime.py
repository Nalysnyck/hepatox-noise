"""Розклад похибки метамоделі за режимом перенесення (ADR-0006).

Зведений показник схеми `lodo_oe` виявився середнім двох якісно різних
режимів, і це середнє не описувало жодного з них.

Відкладаючи набір, схема вилучає з навчання все, що з ним суттєво
перетинається. Для інструментальних шардів це один сусідній шард, і в навчанні
лишаються обидві родини джерел — модель передбачає набір того домену, який
бачила. Для клінічних наборів перетин між собою становить 66-99 %, тому
вилучалися **всі** клінічні одразу: модель навчалася лише на інструментальних
даних і переносилася на клінічні, яких ніколи не бачила.

Отже, чотири з десяти розбиттів мовчки вимірювали перенесення **між доменами**,
а не узагальнення на новий набір, як заявлено. Виміряна різниця величезна —
MAE 0,036 проти 0,148, R² 0,84 проти від'ємного, — і зведення їх в одне число
0,081 приховувало і те, що метод у межах домену працює, і те, що між доменами
він не працює.

Модуль обчислює цей розклад із таблиці прогнозів, щоб висновок відтворювався, а
не наводився з пам'яті. Після зведення клінічних джерел у корпус (ADR-0006)
режим «поза доменом» у схемі `lodo_oe` зникає — перенесення між родинами
джерел лишається предметом окремої схеми `losfo`, де воно й має вимірюватися.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import metrics as ev
from ..features import selection as ft
from ..evaluation import schemes as sp

IN_DOMAIN = 'в домені'
OUT_OF_DOMAIN = 'поза доменом'


def regimes(meta: pd.DataFrame, overlap: pd.DataFrame | None,
            scheme: str = 'lodo_oe', max_overlap: float = 0.25) -> dict[str, str]:
    """Для кожного розбиття: чи лишилася в навчанні родина відкладеного набору."""
    df = ft.drop_clean(meta)
    out: dict[str, str] = {}
    for d in sp.splits(df, scheme=scheme, overlap=overlap, max_overlap=max_overlap):
        fams = {sp.family_of(x) for x in df.loc[d['train_mask'], 'dataset'].unique()}
        out[d['name']] = IN_DOMAIN if sp.family_of(d['name']) in fams else OUT_OF_DOMAIN
    return out


def decompose(preds: pd.DataFrame, meta: pd.DataFrame,
              overlap: pd.DataFrame | None, scheme: str = 'lodo_oe',
              max_overlap: float = 0.25) -> pd.DataFrame:
    """Метрики окремо за режимами перенесення для кожної архітектури."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    reg = regimes(meta, overlap, scheme, max_overlap)
    q = preds[preds['scheme'] == scheme].copy()
    q['режим'] = q['held_out'].map(reg)

    rows: list[dict] = []
    for (arch, mode), g in q.groupby(['arch', 'режим'], dropna=True):
        row = {'arch': arch, 'режим': mode, 'n': int(len(g)),
               'наборів': int(g['held_out'].nunique())}
        if g['eps_hat'].notna().any():
            m = ev.regression_metrics(g['eps_true'].to_numpy(), g['eps_lo'].to_numpy(),
                                      g['eps_hat'].to_numpy(), g['eps_hi'].to_numpy())
            row.update(mae=m['mae'], r2=m['r2'], picp=m['picp'])
        if g['type_pred'].notna().all() and g['type_pred'].nunique() > 1:
            row.update(
                type_bacc=balanced_accuracy_score(g['noise_type'], g['type_pred']),
                type_f1=f1_score(g['noise_type'], g['type_pred'], average='macro'))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['arch', 'режим']).reset_index(drop=True)


def per_dataset(preds: pd.DataFrame, meta: pd.DataFrame,
                overlap: pd.DataFrame | None, arch: str,
                scheme: str = 'lodo_oe') -> pd.DataFrame:
    """Похибка та систематичний зсув за кожним відкладеним набором.

    Зсув наводиться окремо від MAE навмисно: систематична недооцінка рівня шуму
    в незнайомому домені — зовсім інша вада, ніж випадковий розкид, і лікується
    вона інакше.
    """
    reg = regimes(meta, overlap, scheme)
    q = preds[(preds['scheme'] == scheme) & (preds['arch'] == arch)].copy()
    q['err'] = q['eps_hat'] - q['eps_true']
    g = q.groupby('held_out').agg(n=('err', 'size'),
                                  зсув=('err', 'mean'),
                                  mae=('err', lambda s: s.abs().mean()))
    g['режим'] = [reg.get(i, '?') for i in g.index]
    return g.reset_index().sort_values(['режим', 'mae']).reset_index(drop=True)
