"""Контракт на вхідні дані користувача та їх валідація.

Система діагностує *уже підготовлений* набір даних: таблицю сполук із бінарними
мітками. Цей модуль визначає, що саме можна завантажити, і перетворює будь-який
допустимий варіант у внутрішній контракт Data Layer (п. 2.4.1), попутно формуючи
структурований звіт про підготовку — той самий, що його система показує
користувачеві перед запуском діагностики.

Свідоме проєктне рішення: завантажений файл **не** приймається «як є». Він
проходить ту саму стандартизацію RDKit, що й еталонні набори (п. 2.1.4) —
інакше оцінка ε̂ була б непорівнянною з навчальною вибіркою мета-рівня, де всі
структури канонізовані однаково.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Межі обсягу визначені в `stages.py` разом з етапом, який їх перевіряє;
# тут вони лише перевикористовуються, щоб опис контракту (`schema()`) не міг
# розійтися з фактичною перевіркою.
from .stages import MAX_ROWS, MIN_ROWS, RECOMMENDED_RANGE  # noqa: E402

# Назви стовпців, що розпізнаються автоматично (без урахування регістру й пробілів)
SMILES_ALIASES = ('smiles', 'canonical_smiles', 'canonicalsmiles', 'smiles_string',
                  'structure', 'mol', 'molecule', 'smi')
LABEL_ALIASES = ('label', 'y', 'target', 'class', 'activity', 'outcome', 'toxic',
                 'hepatotoxicity', 'dili', 'is_toxic', 'active')
ID_ALIASES = ('id', 'cid', 'name', 'compound', 'compound_name', 'drug', 'drug_name',
              'mol_id', 'identifier')

# Допустимі кодування бінарної мітки -> 1 (позитивний клас) / 0 (негативний)
POSITIVE_TOKENS = {'1', '1.0', 'pos', 'positive', 'active', 'toxic', 'hepatotoxic',
                   'yes', 'y', 'true', 't', 'dili', 'most-dili-concern',
                   'less-dili-concern'}
NEGATIVE_TOKENS = {'0', '0.0', 'neg', 'negative', 'inactive', 'nontoxic', 'non-toxic',
                   'no', 'n', 'false', 'f', 'no-dili', 'no-dili-concern'}

ACCEPTED_FORMATS = ('.csv', '.tsv', '.txt')


@dataclass
class ValidationReport:
    """Структурований звіт про підготовку завантаженого набору."""

    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    detected: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    conflicts: list[dict] = field(default_factory=list)
    preview: list[dict] = field(default_factory=list)

    def fail(self, msg: str) -> 'ValidationReport':
        self.ok = False
        self.errors.append(msg)
        return self

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> dict:
        return {'ok': self.ok, 'errors': self.errors, 'warnings': self.warnings,
                'detected': self.detected, 'stats': self.stats,
                'conflicts': self.conflicts[:50], 'preview': self.preview}


def schema() -> dict:
    """Машиночитний опис контракту — віддається фронтендом користувачеві."""
    return {
        'formats': list(ACCEPTED_FORMATS),
        'separator': 'comma, tab or semicolon — detected automatically',
        'encoding': 'UTF-8 (cp1251 is also accepted)',
        'columns': [
            {'role': 'smiles', 'required': True, 'type': 'string',
             'aliases': list(SMILES_ALIASES),
             'description': 'the structure of the compound as SMILES; it goes '
                            'through RDKit standardisation (salts stripped, '
                            'charges neutralised, tautomers normalised, '
                            'canonicalised)'},
            {'role': 'label', 'required': True, 'type': 'binary',
             'aliases': list(LABEL_ALIASES),
             'accepted_values': {'positive': sorted(POSITIVE_TOKENS),
                                 'negative': sorted(NEGATIVE_TOKENS)},
             'description': 'the binary hepatotoxicity label; rows with an '
                            'empty or unrecognised label are dropped'},
            {'role': 'id', 'required': False, 'type': 'string',
             'aliases': list(ID_ALIASES),
             'description': 'an identifier or name for the compound; it is '
                            'generated automatically when absent'},
        ],
        'size': {'min_rows': MIN_ROWS, 'max_rows': MAX_ROWS,
                 'recommended': list(RECOMMENDED_RANGE),
                 'note': 'the meta-model was trained on datasets of the order '
                         'of 10³ compounds (§ 2.1.6, assumption 3); markedly '
                         'different scales call for retraining it'},
        'preprocessing': [
            'salts and counter-ions removed, the largest covalent fragment kept',
            'charges neutralised',
            'tautomers normalised',
            'stereochemistry markers removed',
            'SMILES canonicalised',
            'inorganic compounds and mixtures excluded',
            'deduplicated by canonical SMILES, conflicting labels recorded '
            'separately',
            'Bemis-Murcko scaffold folds assigned',
        ],
        'requirements': [
            'both classes must be present',
            'the minority class must be at least 5 %',
            'at least 150 compounds after standardisation',
        ],
    }


def _read_table(content: bytes, filename: str = '') -> pd.DataFrame:
    """Читання таблиці з автовизначенням розділювача та кодування."""
    last: Exception | None = None
    for enc in ('utf-8', 'utf-8-sig', 'cp1251'):
        for sep in (None, ',', '\t', ';'):
            try:
                df = pd.read_csv(io.BytesIO(content), sep=sep, encoding=enc,
                                 engine='python' if sep is None else 'c',
                                 low_memory=False)
                if df.shape[1] >= 2:
                    return df
            except Exception as e:  # noqa: PERF203
                last = e
    raise ValueError(f'could not read the table: {last}')


def _match_column(cols: list[str], aliases: tuple[str, ...]) -> str | None:
    norm = {c: c.strip().lower().replace(' ', '_') for c in cols}
    for c, n in norm.items():
        if n in aliases:
            return c
    for c, n in norm.items():                 # частковий збіг як резерв
        if any(a in n for a in aliases):
            return c
    return None


def parse_label(v) -> float:
    """Нормалізація мітки до 1/0; NaN для нерозпізнаних значень."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return float('nan')
    s = str(v).strip().lower()
    if s in POSITIVE_TOKENS:
        return 1.0
    if s in NEGATIVE_TOKENS:
        return 0.0
    try:
        f = float(s)
        if f in (0.0, 1.0):
            return f
    except ValueError:
        pass
    return float('nan')


def validate_and_prepare(content: bytes, filename: str = '', cfg=None,
                         smiles_col: str | None = None,
                         label_col: str | None = None,
                         id_col: str | None = None) -> tuple[pd.DataFrame | None,
                                                             ValidationReport]:
    """Перетворює завантажений файл у таблицю-контракт Data Layer.

    Повертає (таблиця або None, звіт). Таблиця має стовпці cid, name, smiles,
    label, scaffold_fold — той самий контракт, що й для еталонних наборів.

    Сама послідовність живе в `stages.py` і виконується покроково також
    конвеєром `pipelines.ingest`; тут вона лише складається в один виклик,
    щоб CLI і наявний API працювали без змін.
    """
    from . import stages as sg

    rep = ValidationReport()

    def take(stage: 'sg.Stage') -> bool:
        rep.stats.update(stage.stats)
        for w in stage.warnings:
            rep.warn(w)
        if 'detected' in stage.extra:
            rep.detected = stage.extra['detected']
        if 'conflicts' in stage.extra:
            rep.conflicts = stage.extra['conflicts']
        if not stage.ok:
            rep.fail(stage.error or 'невідома помилка')
            return False
        return True

    st = sg.read_table(content, filename)
    if not take(st):
        return None, rep
    raw = st.data

    st = sg.detect_columns(raw, smiles_col, label_col, id_col)
    if not take(st):
        return None, rep
    sc, lc, ic = st.data

    st = sg.parse_labels(raw, sc, lc, ic)
    if not take(st):
        return None, rep

    st = sg.standardize_structures(st.data)
    if not take(st):
        return None, rep

    st = sg.deduplicate(st.data)
    if not take(st):
        return None, rep
    df = st.data

    st = sg.check_composition(df)
    if not take(st):
        return None, rep
    y = st.data

    n_folds = int(cfg.data['n_scaffold_folds']) if cfg is not None else 5
    seed = int(cfg['seed']) if cfg is not None else 0
    st = sg.assign_folds(df, y, n_folds, seed)
    if not take(st):
        return None, rep
    out = st.data

    rep.preview = out.head(8).to_dict(orient='records')
    return out, rep
