"""Етапи приймання набору — кожен окремою функцією.

Навіщо. Приймання було однією функцією на 110 рядків. Користувач бачив лише
підсумок: «готово» або «відмова», і не бачив, **на якому саме етапі** його
набір втратив 40 сполук. Веб-застосунок має показувати послідовність обробки,
а для цього вона мусить існувати в коді як послідовність, а не як один виклик.

Етапи складаються двома способами: `validate.validate_and_prepare` викликає їх
по порядку й повертає один звіт (так працюють CLI і наявні тести), а
`pipelines.ingest` робить із них кроки конвеєра з подіями. Код один і той
самий, тому розійтися ці шляхи не можуть; це перевіряє контрактний тест
`src/tests/contract/test_ingest_paths_agree.py`.

Кожен етап повертає `Stage`: дані, діагностику й перелік проблем. Етап нічого
не друкує і не знає про шину подій — інакше його не можна було б викликати з
тесту.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MIN_ROWS = 150
MAX_ROWS = 6000
RECOMMENDED_RANGE = (500, 2500)


@dataclass
class Stage:
    """Результат одного етапу: дані + що з ними сталося."""

    data: Any = None
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


# ------------------------------------------------------------------ 1. читання

def read_table(content: bytes, filename: str = '') -> Stage:
    """Розбирає завантажений файл у таблицю (CSV, TSV або Excel)."""
    from .validate import _read_table

    try:
        raw = _read_table(content, filename)
    except ValueError as e:
        return Stage(error=str(e))
    return Stage(data=raw, stats={'rows_in_file': int(len(raw)),
                                  'columns_in_file': [str(c) for c in raw.columns]})


# -------------------------------------------------------- 2. розпізнавання полів

def detect_columns(raw: pd.DataFrame, smiles_col: str | None = None,
                   label_col: str | None = None, id_col: str | None = None) -> Stage:
    """Знаходить стовпці зі структурою, міткою та ідентифікатором."""
    from .validate import (ID_ALIASES, LABEL_ALIASES, SMILES_ALIASES, _match_column)

    cols = [str(c) for c in raw.columns]
    sc = smiles_col or _match_column(cols, SMILES_ALIASES)
    lc = label_col or _match_column(cols, LABEL_ALIASES)
    ic = id_col or _match_column(cols, ID_ALIASES)
    detected = {'smiles_column': sc, 'label_column': lc, 'id_column': ic}

    if sc is None:
        return Stage(error='no SMILES structure column found — '
                           f'expected one of: {", ".join(SMILES_ALIASES[:5])}…',
                     extra={'detected': detected})
    if lc is None:
        return Stage(error='no binary label column found — '
                           f'expected one of: {", ".join(LABEL_ALIASES[:5])}…',
                     extra={'detected': detected})
    if len(raw) > MAX_ROWS:
        return Stage(error=f'{len(raw)} rows — above the limit of {MAX_ROWS}',
                     extra={'detected': detected})
    return Stage(data=(sc, lc, ic), extra={'detected': detected})


# ------------------------------------------------------------------- 3. мітки

def parse_labels(raw: pd.DataFrame, sc: str, lc: str, ic: str | None) -> Stage:
    """Переводить мітки в 0/1 і вилучає рядки, де мітку розпізнати не вдалося."""
    from .validate import parse_label

    df = pd.DataFrame({
        'name': raw[ic].astype(str) if ic else [f'row_{i}' for i in range(len(raw))],
        'smiles_raw': raw[sc].astype(str),
        'label': raw[lc].map(parse_label),
    })
    n_bad = int(df['label'].isna().sum())
    df = df[df['label'].notna()]
    st = Stage(data=df, stats={'dropped_unparsed_label': n_bad})
    if n_bad:
        st.warnings.append(f'{n_bad} rows dropped: the label was not recognised')
    return st


# ------------------------------------------------------------ 4. стандартизація

def standardize_structures(df: pd.DataFrame) -> Stage:
    """Канонізує структури тим самим кодом, що й для еталонних наборів (п. 2.1.4)."""
    from ..preprocessing.standardize import standardize

    df = df.copy()
    df['smiles'] = df['smiles_raw'].map(standardize)
    n_bad = int(df['smiles'].isna().sum())
    df = df[df['smiles'].notna()]
    st = Stage(data=df, stats={'dropped_no_structure': n_bad})
    if n_bad:
        st.warnings.append(f'{n_bad} compounds dropped: invalid structure, '
                           f'inorganic compound or mixture')
    return st


# ------------------------------------------------------------- 5. дедуплікація

def deduplicate(df: pd.DataFrame) -> Stage:
    """Злиття однакових канонічних структур із фіксацією суперечливих міток.

    Суперечливі мітки не відкидаються тихо: однакова структура з різними
    мітками — це прямий емпіричний слід неузгодженості розмітки, тобто саме
    те, що система й оцінює.
    """
    g = df.groupby('smiles')['label'].nunique()
    conflicting = set(g[g > 1].index)
    conflicts: list[dict] = []
    warnings: list[str] = []
    if conflicting:
        sub = df[df['smiles'].isin(conflicting)]
        conflicts = [{'smiles': k, 'names': list(v['name'].astype(str))[:6],
                      'labels': sorted(set(v['label'].astype(int)))}
                     for k, v in sub.groupby('smiles')]
        warnings.append(
            f'{len(conflicting)} canonical structures carry conflicting labels — '
            f'a direct empirical indicator of labelling inconsistency')
    n_before = len(df)
    out = df.drop_duplicates('smiles', keep='first').reset_index(drop=True)
    return Stage(data=out, warnings=warnings,
                 stats={'duplicates_removed': int(n_before - len(out)),
                        'conflicting_structures': int(len(conflicting))},
                 extra={'conflicts': conflicts})


# --------------------------------------------------------------- 6. склад набору

def check_composition(df: pd.DataFrame) -> Stage:
    """Перевіряє обсяг і збалансованість: чи оцінка ε̂ взагалі застосовна."""
    if len(df) < MIN_ROWS:
        return Stage(error=f'{len(df)} compounds remain after standardisation — '
                           f'below the minimum of {MIN_ROWS}')
    y = df['label'].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return Stage(error='the dataset contains only one class')
    minority = float(min(y.mean(), 1 - y.mean()))
    if minority < 0.05:
        return Stage(error=f'the minority class is {minority:.1%} — below 5 %')

    st = Stage(data=y)
    if minority < 0.15:
        st.warnings.append(f'the dataset is strongly imbalanced (minority class {minority:.1%})')
    if not (RECOMMENDED_RANGE[0] <= len(df) <= RECOMMENDED_RANGE[1]):
        st.warnings.append(
            f'{len(df)} compounds — outside the recommended range of '
            f'{RECOMMENDED_RANGE[0]}–{RECOMMENDED_RANGE[1]}; the estimate still '
            f'applies, but its accuracy was validated within that range')
    return st


# ------------------------------------------------------------ 7. каркасні згортки

def assign_folds(df: pd.DataFrame, y: np.ndarray, n_folds: int = 5,
                 seed: int = 0) -> Stage:
    """Складає таблицю-контракт і розкладає сполуки на каркасні згортки (ADR-0002)."""
    from ..preprocessing.splits import scaffold_folds, scaffold_stats

    out = pd.DataFrame({
        'cid': [f'up_{i:05d}' for i in range(len(df))],
        'name': df['name'].values,
        'smiles': df['smiles'].values,
        'label': y,
    })
    out['scaffold_fold'] = scaffold_folds(out['smiles'].tolist(), n_folds, seed)
    s = scaffold_stats(out['smiles'].tolist())
    return Stage(data=out, stats={
        'n_final': int(len(out)), 'pos_rate': float(y.mean()),
        'n_positive': int(y.sum()), 'n_negative': int(len(y) - y.sum()),
        'n_scaffolds': int(s['n_scaffolds']),
        'scaffold_diversity': round(float(s['scaffold_diversity']), 4),
        'acyclic_fraction': round(float(s['acyclic_fraction']), 4),
        'n_scaffold_folds': n_folds,
    })


# Опис етапів для веб-застосунку: порядок, назви, що саме перевіряється.
STAGE_ORDER: tuple[tuple[str, str, str], ...] = (
    ('read', 'Reading the file', 'CSV, TSV or Excel; encoding and delimiter are detected'),
    ('detect', 'Field detection', 'finds the structure, label and name columns'),
    ('labels', 'Label normalisation', 'class markers converted to 0/1'),
    ('standardize', 'Structure standardisation',
     'RDKit canonicalisation, salts and mixtures removed — as for the reference datasets'),
    ('deduplicate', 'Deduplication',
     'identical structures merged; conflicting labels kept as a finding'),
    ('composition', 'Composition check', 'size, both classes present, balance'),
    ('folds', 'Scaffold folds', 'split by Murcko scaffolds (ADR-0002)'),
)
