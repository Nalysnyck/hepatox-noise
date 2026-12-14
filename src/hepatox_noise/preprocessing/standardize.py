"""Шар 03_primary: стандартизація структур і розмітки (п. 2.1.4, ADR-0002).

Стандартизація виконується за усталеною практикою підготовки хемоінформатичних
наборів: прибирання, вибір найбільшого ковалентного фрагмента (солі та
противаги), знейтралізація заряду, канонізація таутомерів, відкидання
неорганіки та тривіальних структур.

Ключове наукове рішення (ADR-0002). Дублікати за структурою розділяються на два
випадки:

  * **узгоджені** — усі записи мають однакову мітку; лишається один запис;
  * **конфліктні** — записи мають різні мітки; **усі вилучаються**.

Раніше для конфліктних дублікатів лишався довільний («перший») запис. Це вносило
в еталонну (чисту) копію набору реальний шум невідомого рівня, а саме чиста копія
задає профіль z₀, щодо якого нормуються всі ознаки (2.1). Оскільки предмет роботи —
саме рівень шуму розмітки, таке забруднення еталона недопустиме.

Дедуплікація виконується за **InChIKey** (стійкіший за канонічний SMILES до
відмінностей у поданні), з запасним варіантом за канонічним SMILES.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as ms

RDLogger.DisableLog('rdApp.*')

_TOOLS: dict[str, object] = {}


def _tools() -> dict[str, object]:
    """Ліниве створення інструментів RDKit (створюються один раз на процес)."""
    if not _TOOLS:
        _TOOLS['chooser'] = ms.LargestFragmentChooser(preferOrganic=True)
        _TOOLS['uncharger'] = ms.Uncharger()
        _TOOLS['taut'] = ms.TautomerEnumerator()
    return _TOOLS


def standardize(smi: str | None) -> str | None:
    """Канонічний SMILES або None (невалідна / неорганічна / тривіальна структура)."""
    if not isinstance(smi, str) or not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    t = _tools()
    try:
        m = ms.Cleanup(m)
        m = t['chooser'].choose(m)                 # солі та противаги
        m = t['uncharger'].uncharge(m)
        if not any(a.GetSymbol() == 'C' for a in m.GetAtoms()):
            return None                            # неорганіка
        if m.GetNumHeavyAtoms() < 3:
            return None                            # тривіальна структура
        m = t['taut'].Canonicalize(m)
        Chem.RemoveStereochemistry(m)
        out = Chem.MolToSmiles(m)
    except Exception:
        return None
    return out if Chem.MolFromSmiles(out) else None


def inchikey(smi: str) -> str:
    """InChIKey канонічної структури; порожній рядок, якщо не обчислюється."""
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m) if m is not None else ''
    except Exception:
        return ''


# --------------------------------------------------------------- завантаження джерел

def _cache(paths) -> dict:
    p = Path(paths.interim) / 'pubchem_cache.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def _binarize_dili(c) -> int | None:
    """Бінаризація категорій DILIrank: vMost/Most/vLess/Less -> 1, No-DILI -> 0."""
    c = str(c).lower()
    if c.startswith(('vmost', 'most', 'vless', 'less')):
        return 1
    if 'no-dili' in c or c.startswith(('vno', 'no')):
        return 0
    return None                                    # Ambiguous та нерозпізнане


def load_sources(paths) -> dict[str, pd.DataFrame]:
    """Сирі джерела -> уніфіковані таблиці (name, smiles_raw, label_raw, label, ambiguous)."""
    raw, interim = Path(paths.raw), Path(paths.interim)
    cache = _cache(paths)

    def smiles_for(name):
        v = cache.get(str(name).strip())
        return v['smiles'] if isinstance(v, dict) else None

    d: dict[str, pd.DataFrame] = {}

    r = pd.read_csv(raw / 'dilirank.csv')
    d['dilirank'] = pd.DataFrame({'name': r['Compound Name'], 'label_raw': r['vDILIConcern']})
    r = pd.read_csv(raw / 'dilirank2.csv')
    d['dilirank2'] = pd.DataFrame({'name': r['CompoundName'], 'label_raw': r['vDILI-Concern']})
    r = pd.read_csv(raw / 'dilist.csv')
    d['dilist'] = pd.DataFrame({'name': r['CompoundName'],
                                'label_raw': r['DILIst Classification ']})
    for k in ('dilirank', 'dilirank2'):
        d[k]['label'] = d[k]['label_raw'].map(_binarize_dili)
        d[k]['ambiguous'] = d[k]['label_raw'].astype(str).str.lower().str.contains('ambiguous')
    d['dilist']['label'] = d['dilist']['label_raw'].astype(int)
    d['dilist']['ambiguous'] = False
    for k in ('dilirank', 'dilirank2', 'dilist'):
        d[k]['smiles_raw'] = d[k]['name'].map(smiles_for)

    r = pd.read_csv(raw / 'liew.csv')
    d['liew'] = pd.DataFrame({'name': r['name'], 'smiles_raw': r['smiles'],
                              'label_raw': r['class'],
                              'label': (r['class'] == 'positive').astype(int),
                              'ambiguous': False})

    r = pd.read_csv(raw / 'tox21.csv')
    r = r[r['SR-MMP'].notna()]
    d['tox21_srmmp'] = pd.DataFrame({'name': r['mol_id'], 'smiles_raw': r['smiles'],
                                     'label_raw': r['SR-MMP'],
                                     'label': r['SR-MMP'].astype(int), 'ambiguous': False})

    # власні набори з PubChem BioAssay: мітка — консенсус незалежних аналізів
    for key in ('hepatox_pc', 'hepatox_pc2'):
        p = raw / f'{key}.csv'
        if not p.exists():
            continue
        r = pd.read_csv(p)
        cols = {'name': r['name'], 'smiles_raw': r['smiles'], 'label_raw': r['label_raw'],
                'label': r['label'], 'ambiguous': r['ambiguous'].astype(bool)}
        for extra in ('n_tested', 'n_active', 'active_fraction', 'disagreement',
                      'confidence', 'panel'):
            if extra in r.columns:
                cols[extra] = r[extra]
        d[key] = pd.DataFrame(cols)

    # механістичні панелі PubChem (кожна — окремий базовий набір)
    for p in sorted(raw.glob('panel_*.csv')):
        r = pd.read_csv(p)
        d[p.stem] = pd.DataFrame({'name': r['name'], 'smiles_raw': r['smiles'],
                                  'label_raw': r['label_raw'], 'label': r['label'],
                                  'ambiguous': r['ambiguous'].astype(bool)})

    p = interim / 'livertox.csv'
    if p.exists():
        r = pd.read_csv(p)
        r = r[r['likelihood_letter'].notna()]
        d['livertox'] = pd.DataFrame({'name': r['name'], 'label_raw': r['likelihood'],
                                      'ambiguous': False,
                                      'likelihood_letter': r['likelihood_letter'].values,
                                      'label': pd.NA,
                                      'smiles_raw': [smiles_for(n) for n in r['name']]})
    return d


# ------------------------------------------------------------------- дедуплікація

def deduplicate(df: pd.DataFrame, key: str = 'inchikey') -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Прибирає дублікати за структурою; конфліктні за міткою вилучає (ADR-0002).

    Повертає (очищена таблиця, таблиця дублікатів для звіту, статистика).
    """
    g = df.groupby(key)['label']
    n_labels = g.nunique(dropna=True)
    conflicting = set(n_labels[n_labels > 1].index)

    df = df.copy()
    df['dup_conflict'] = df[key].isin(conflicting)
    dups = df[df.duplicated(key, keep=False)].sort_values(key)

    kept = df[~df['dup_conflict']].drop_duplicates(key, keep='first')
    stats = {
        'duplicate_rows': int(len(dups)),
        'conflicting_structures': int(len(conflicting)),
        'conflicting_rows_dropped': int(df['dup_conflict'].sum()),
        'consistent_duplicates_collapsed': int(
            len(df[~df['dup_conflict']]) - len(kept)),
    }
    return kept.drop(columns=['dup_conflict']), dups, stats


def build(paths, verbose: bool = True) -> pd.DataFrame:
    """Стандартизує всі джерела і записує шар 03_primary. Повертає зведення."""
    out_dir = Path(paths.primary)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: list[dict] = []
    for k, df in load_sources(paths).items():
        n0 = len(df)
        df = df.copy()
        df['smiles'] = df['smiles_raw'].map(standardize)
        no_struct = int(df['smiles'].isna().sum())
        df = df[df['smiles'].notna()].copy()
        df['inchikey'] = df['smiles'].map(inchikey)
        # якщо InChIKey не обчислився, ключем стає канонічний SMILES
        df.loc[df['inchikey'] == '', 'inchikey'] = df.loc[df['inchikey'] == '', 'smiles']

        kept, dups, st = deduplicate(df)
        dups.to_csv(out_dir / f'{k}_duplicates.csv', index=False)
        kept = kept.assign(dataset=k).reset_index(drop=True)
        kept.to_parquet(out_dir / f'{k}.parquet', index=False)

        row = {'dataset': k, 'raw': n0, 'no_structure': no_struct, **st,
               'final': len(kept),
               'pos': int((kept['label'] == 1).sum()),
               'neg': int((kept['label'] == 0).sum())}
        stats.append(row)
        if verbose:
            print(f'[{k}] {n0} -> {len(kept)} (без структури {no_struct}, '
                  f'конфліктних вилучено {st["conflicting_rows_dropped"]})', flush=True)

    s = pd.DataFrame(stats)
    s.to_csv(out_dir / 'summary.csv', index=False)
    return s


if __name__ == '__main__':
    from ..core import Paths, load_config

    print(build(Paths.from_cfg(load_config())).to_string(index=False))
