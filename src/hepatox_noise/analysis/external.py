"""Перевірка зовнішньої валідності на контрольних сценаріях (п. 2.1.6, припущення 2).

Три сценарії з відомим наперед очікуваним результатом:
  1) сполуки категорії Ambiguous-DILI-concern — експертно визнані суперечливими,
     тому мають отримувати систематично вищі оцінки sᵢ за будь-якої призначеної мітки;
  2) сполуки, перекласифіковані між DILIrank v1 та DILIrank 2.0 — зміна експертного
     рішення є незалежним свідченням ненадійності початкової мітки;
  3) міжджерельна узгодженість DILIrank / DILIst / Liew / LiverTox — емпірична
     оцінка внутрішньої неузгодженості галузевих анотацій, що є природним
     орієнтиром для абсолютної величини ε̂ на реальних даних.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core import Cfg, Paths


# --------------------------------------------------------- 1) категорія Ambiguous

def ambiguous_compounds(paths: Paths) -> pd.DataFrame:
    """Сполуки Ambiguous-DILI-concern зі стандартизованими структурами."""
    frames = []
    for name in ('dilirank', 'dilirank2'):
        p = paths.primary / f'{name}.parquet'
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if 'ambiguous' not in df.columns:
            continue
        a = df[df['ambiguous'].fillna(False).astype(bool)]
        if len(a):
            frames.append(a.assign(source=name)[['name', 'smiles', 'label_raw', 'source']])
    return (pd.concat(frames, ignore_index=True).drop_duplicates('smiles')
            if frames else pd.DataFrame(columns=['name', 'smiles', 'label_raw', 'source']))


def ambiguous_control(cfg: Cfg, paths: Paths, base: str = 'dilirank',
                      assigned_label: int = -1) -> pd.DataFrame:
    """Таблиця «базовий набір + сполуки Ambiguous з призначеною міткою».

    Діагностика такого набору має давати вищі sᵢ саме для долучених сполук.

    `assigned_label = -1` (за замовчуванням) призначає мітки *випадково* із
    зерном конфігурації. Це найчесніший варіант контролю: експертно визнана
    суперечливість означає, що для цих сполук правильна мітка невідома, тож за
    випадкового призначення приблизно половина міток хибна за побудовою, і
    система має позначати їх частіше за сполуки з упевненою розміткою. Фіксована
    мітка (0 або 1) натомість корелює з базовим балансом класів і робить контроль
    менш інформативним.
    """
    from ..data.bundle import prepare_table, prepared_path

    pp = prepared_path(paths, base, cfg)
    table = pd.read_parquet(pp) if pp.exists() else prepare_table(cfg, paths, base)
    amb = ambiguous_compounds(paths)
    amb = amb[~amb['smiles'].isin(set(table['smiles']))]
    if int(assigned_label) < 0:
        rng = np.random.default_rng(int(cfg['seed']))
        labels = rng.integers(0, 2, size=len(amb))
    else:
        labels = np.full(len(amb), int(assigned_label), dtype=int)
    add = pd.DataFrame({'cid': [f'amb_{i:05d}' for i in range(len(amb))],
                        'name': amb['name'].values, 'smiles': amb['smiles'].values,
                        'label': labels})
    out = pd.concat([table.assign(is_ambiguous=False),
                     add.assign(is_ambiguous=True)], ignore_index=True)
    out['scaffold_fold'] = np.nan
    return out


def summarize_control(inst: pd.DataFrame, flag_col: str) -> dict[str, float]:
    """Порівняння sᵢ контрольної групи з рештою набору (AUROC + різниця середніх)."""
    from sklearn.metrics import roc_auc_score

    if flag_col not in inst.columns or inst[flag_col].nunique() < 2:
        return {}
    y = inst[flag_col].astype(int).to_numpy()
    s = inst['s_noisy'].to_numpy(dtype=float)
    return {'n_flagged': int(y.sum()), 'n_other': int((1 - y).sum()),
            's_mean_flagged': float(s[y == 1].mean()), 's_mean_other': float(s[y == 0].mean()),
            'auroc_flagged_vs_other': float(roc_auc_score(y, s)),
            'mean_diff': float(s[y == 1].mean() - s[y == 0].mean())}


# -------------------------------------------- 2) перекласифікація DILIrank v1 -> v2

def reclassified_compounds(paths: Paths) -> pd.DataFrame:
    """Сполуки, бінарна мітка яких змінилася між DILIrank v1 та DILIrank 2.0."""
    a = pd.read_parquet(paths.primary / 'dilirank.parquet')
    b = pd.read_parquet(paths.primary / 'dilirank2.parquet')
    a = a[a['label'].notna()][['smiles', 'name', 'label', 'label_raw']]
    b = b[b['label'].notna()][['smiles', 'label', 'label_raw']]
    j = a.merge(b, on='smiles', suffixes=('_v1', '_v2'))
    j['changed'] = j['label_v1'].astype(int) != j['label_v2'].astype(int)
    j['raw_changed'] = j['label_raw_v1'].astype(str) != j['label_raw_v2'].astype(str)
    return j


def reclassification_control(paths: Paths, inst: pd.DataFrame) -> dict[str, float]:
    """Чи отримують перекласифіковані сполуки вищі sᵢ при діагностиці DILIrank v1."""
    rc = reclassified_compounds(paths)
    changed = set(rc.loc[rc['changed'], 'smiles'])
    if 'smiles' not in inst.columns or not changed:
        return {}
    df = inst.copy()
    df['reclassified'] = df['smiles'].isin(changed)
    return {**summarize_control(df, 'reclassified'),
            'n_reclassified_total': int(rc['changed'].sum()),
            'n_matched': int(len(rc))}


# ------------------------------------------------- 3) міжджерельна узгодженість

LIVERTOX_POS = ('A', 'B')
LIVERTOX_NEG = ('D', 'E')


def livertox_binary(paths: Paths) -> pd.DataFrame:
    """Бінаризація оцінок ймовірності LiverTox: A/B -> позитивний, D/E -> негативний.

    Категорія C (ймовірна, але рідкісна) свідомо виключається як проміжна.
    """
    df = pd.read_parquet(paths.primary / 'livertox.parquet')
    col = 'likelihood_letter'
    if col not in df.columns:
        return pd.DataFrame(columns=['smiles', 'label'])
    out = df[df[col].isin(LIVERTOX_POS + LIVERTOX_NEG)].copy()
    out['label'] = out[col].isin(LIVERTOX_POS).astype(int)
    return out[['smiles', 'name', col, 'label']].drop_duplicates('smiles')


def cross_source_agreement(paths: Paths,
                           datasets: tuple[str, ...] = ('dilirank', 'dilirank2', 'dilist',
                                                        'liew')) -> pd.DataFrame:
    """Попарна узгодженість бінарних міток між джерелами за канонічним SMILES."""
    from sklearn.metrics import cohen_kappa_score

    tabs: dict[str, pd.DataFrame] = {}
    for d in datasets:
        p = paths.primary / f'{d}.parquet'
        if p.exists():
            t = pd.read_parquet(p)
            t = t[t['label'].notna()][['smiles', 'label']].drop_duplicates('smiles')
            tabs[d] = t.assign(label=t['label'].astype(int))
    lt = livertox_binary(paths)
    if len(lt):
        tabs['livertox'] = lt[['smiles', 'label']]

    names = list(tabs)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            m = tabs[a].merge(tabs[b], on='smiles', suffixes=('_a', '_b'))
            if len(m) < 10:
                continue
            disagree = float((m['label_a'] != m['label_b']).mean())
            try:
                kappa = float(cohen_kappa_score(m['label_a'], m['label_b']))
            except Exception:
                kappa = float('nan')
            rows.append({'source_a': a, 'source_b': b, 'n_overlap': int(len(m)),
                         'disagreement_rate': disagree, 'cohen_kappa': kappa,
                         'pos_rate_a': float(m['label_a'].mean()),
                         'pos_rate_b': float(m['label_b'].mean()),
                         'independent': _is_independent_pair(a, b)})
    out = pd.DataFrame(rows)
    return out.sort_values(['independent', 'disagreement_rate'], ascending=[False, False])


# Пари джерел, які НЕ є незалежними за побудовою, тому їхня узгодженість не може
# слугувати оцінкою рівня шуму: DILIst побудований включенням неоднозначних міток
# DILIrank, а DILIrank 2.0 є переглянутою версією DILIrank v1.
DEPENDENT_PAIRS = {
    frozenset(('dilirank', 'dilist')),
    frozenset(('dilirank2', 'dilist')),
    frozenset(('dilirank', 'dilirank2')),
}


def _is_independent_pair(a: str, b: str) -> bool:
    return frozenset((a, b)) not in DEPENDENT_PAIRS


def convergent_validity(paths: Paths) -> dict:
    """Порівняння оцінок ε̂ з незалежною емпіричною оцінкою рівня шуму.

    Якщо два незалежні джерела анотацій мають рівень помилок ε кожне й помилки
    незалежні, частка розбіжностей між ними становить 2ε(1 − ε) ≈ 2ε. Отже,
    спостережувана міжджерельна розбіжність дає незалежний інтервал для ε, з яким
    можна порівняти оцінки системи — це перевірка конвергентної валідності, що
    не використовує жодної інформації з мета-рівня.
    """
    xs = cross_source_agreement(paths)
    if 'independent' not in xs.columns or not xs['independent'].any():
        return {}
    ind = xs[xs['independent']]['disagreement_rate']
    # розв'язок 2ε(1 − ε) = d щодо ε (менший корінь)
    def eps_from_d(d: float) -> float:
        return float((1.0 - np.sqrt(max(1.0 - 2.0 * d, 0.0))) / 2.0)

    implied = [eps_from_d(float(d)) for d in ind]
    out = {'disagreement_min': float(ind.min()), 'disagreement_max': float(ind.max()),
           'disagreement_mean': float(ind.mean()),
           'implied_eps_min': min(implied), 'implied_eps_max': max(implied),
           'implied_eps_mean': float(np.mean(implied))}

    est = {}
    for p in sorted(paths.reporting.glob('diagnosis_*/summary.json')):
        if 'ambiguous' in p.parent.name:
            continue
        j = json.loads(p.read_text(encoding='utf-8'))
        name = j.get('dataset', p.parent.name)
        est[name] = {'eps_hat': j.get('eps_hat'), 'eps_lo': j.get('eps_lo'),
                     'eps_hi': j.get('eps_hi'),
                     'within_implied_range': bool(out['implied_eps_min'] * 0.5
                                                  <= (j.get('eps_hat') or 0)
                                                  <= out['implied_eps_max'] * 1.5)}
    out['estimates'] = est
    return out


def duplicate_conflict_rates(paths: Paths) -> pd.DataFrame:
    """Частка дублікатів із суперечливими мітками — прямий емпіричний індикатор
    внутрішньої неузгодженості набору (п. 2.1.4).

    Імена стовпців зведення змінилися разом із переписаною стандартизацією
    (ADR-0002): `conflicting_smiles` -> `conflicting_structures` (дедуплікація
    тепер за InChIKey, а не за SMILES), `duplicates_rows` -> `duplicate_rows`.
    Старі імена приймаються, щоб зведення від попередніх прогонів читалися.
    """
    p = paths.primary / 'summary.csv'
    if not p.exists():
        return pd.DataFrame()
    s = pd.read_csv(p)

    def col(*names, default=0):
        for n in names:
            if n in s.columns:
                return s[n]
        return pd.Series(default, index=s.index)

    conflicts = col('conflicting_structures', 'conflicting_smiles')
    dups = col('duplicate_rows', 'duplicates_rows')
    s['conflict_rate'] = conflicts / s['final'].clip(lower=1)
    s['duplicate_rate'] = dups / s['raw'].clip(lower=1)
    # частка записів, фактично вилучених через суперечливу мітку
    s['conflict_drop_rate'] = col('conflicting_rows_dropped') / s['raw'].clip(lower=1)
    return s
