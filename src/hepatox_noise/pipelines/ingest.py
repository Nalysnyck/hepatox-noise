"""Конвеєр приймання набору: файл -> перевірений набір на диску.

Той самий порядок етапів, що й у `ingestion.validate_and_prepare`, але кроками
з подіями: веб показує, на якому етапі набір утратив сполуки і чому.

Останні два кроки — обчислення представлень і збереження — у функції
`validate_and_prepare` відсутні: вона лише готує таблицю. Набір, прийнятий
через конвеєр, одразу стає придатним до прогону діагностики.
"""
from __future__ import annotations

import json
from typing import Any

from ..ingestion import stages as sg
from .base import Context, Pipeline, Step, StepSpec

GROUP_CHECK = 'Validation'
GROUP_PREPARE = 'Preparation'


# ------------------------------------------------------------------- кроки

def _fail(ctx: Context, step: str, stage: sg.Stage) -> None:
    """Перетворює відмову етапу на зрозумілу помилку конвеєра."""
    raise ValueError(stage.error or f'step "{step}" failed')


def _take(ctx: Context, step: str, stage: sg.Stage) -> sg.Stage:
    report = ctx.state.setdefault('report', {'warnings': [], 'stats': {}, 'errors': []})
    report['stats'].update(stage.stats)
    for w in stage.warnings:
        report['warnings'].append(w)
        ctx.log(w, step=step)
    if 'detected' in stage.extra:
        report['detected'] = stage.extra['detected']
    if 'conflicts' in stage.extra:
        report['conflicts'] = stage.extra['conflicts']
    if not stage.ok:
        report['errors'].append(stage.error)
        _fail(ctx, step, stage)
    for k, v in stage.stats.items():
        ctx.log(f'{k}: {v}', step=step)
    return stage


def step_read(ctx: Context) -> dict[str, Any]:
    st = _take(ctx, 'read', sg.read_table(ctx.params['content'],
                                         ctx.params.get('filename', '')))
    return {'raw': st.data}


def step_detect(ctx: Context) -> dict[str, Any]:
    st = _take(ctx, 'detect', sg.detect_columns(
        ctx['raw'], ctx.params.get('smiles_col'), ctx.params.get('label_col'),
        ctx.params.get('id_col')))
    sc, lc, ic = st.data
    return {'columns': {'smiles': sc, 'label': lc, 'id': ic}}


def step_labels(ctx: Context) -> dict[str, Any]:
    c = ctx['columns']
    st = _take(ctx, 'labels', sg.parse_labels(ctx['raw'], c['smiles'], c['label'], c['id']))
    return {'labelled': st.data}


def step_standardize(ctx: Context) -> dict[str, Any]:
    st = _take(ctx, 'standardize', sg.standardize_structures(ctx['labelled']))
    return {'standardized': st.data}


def step_deduplicate(ctx: Context) -> dict[str, Any]:
    st = _take(ctx, 'deduplicate', sg.deduplicate(ctx['standardized']))
    return {'unique': st.data}


def step_composition(ctx: Context) -> dict[str, Any]:
    st = _take(ctx, 'composition', sg.check_composition(ctx['unique']))
    return {'labels': st.data}


def step_folds(ctx: Context) -> dict[str, Any]:
    cfg = ctx.cfg
    st = _take(ctx, 'folds', sg.assign_folds(
        ctx['unique'], ctx['labels'],
        int(cfg.data['n_scaffold_folds']), int(cfg['seed'])))
    return {'table': st.data}


def step_representations(ctx: Context) -> dict[str, Any]:
    """Обчислює чотири представлення молекул — найдовший крок приймання."""
    from ..data.bundle import bundle_from_frame

    name = ctx.params.get('name') or ctx.run_id
    ctx.progress('representations', 0, 4, 'ECFP4')
    bundle = bundle_from_frame(ctx.cfg, name, ctx['table'])
    ctx.progress('representations', 4, 4, 'done')
    ctx.log(f'ECFP {bundle.ecfp.shape}, descriptors {bundle.desc.shape}, '
            f'embeddings {bundle.emb.shape}', step='representations')
    return {'bundle': bundle}


def step_save(ctx: Context) -> dict[str, Any]:
    """Зберігає набір у шарі `08_datasets` та його паспорт у каталозі прогону.

    Саме `08_datasets`, а не `03_primary`: у шарах 00–07 лежать дані
    пояснювальної записки, відтворювані з первинних джерел, і підмішувати до
    них набори користувача означало б, що `make prepare` може їх перезаписати.
    """
    from .runner import safe_name

    name = safe_name(ctx.params.get('name') or ctx.run_id)
    table = ctx['table']
    path = ctx.paths.datasets / f'{name}.parquet'
    table.to_parquet(path, index=False)
    ctx.artifact(path, kind='dataset', step='save')

    # Роль набору задає користувач при завантаженні й змінити її потім не
    # можна: якби навчальний набір можна було пізніше оголосити тестовим,
    # зникла б сама гарантія, заради якої ролі й розділено.
    role = str(ctx.params.get('role', 'test'))
    if role not in ('train', 'test'):
        role = 'test'

    report = ctx.state.get('report', {})
    passport = {
        'name': name, 'run_id': ctx.run_id, 'role': role,
        'source_file': ctx.params.get('filename', ''),
        'n': int(len(table)), 'pos_rate': float(table['label'].mean()),
        'columns': ctx.get('columns'),
        'stats': report.get('stats', {}),
        'warnings': report.get('warnings', []),
        'conflicts': report.get('conflicts', [])[:50],
    }
    # Паспорт лежить поряд із таблицею, а не лише в каталозі прогону: прогін
    # можна видалити, і тоді набір лишився б без ролі й без історії походження.
    sidecar = ctx.paths.datasets / f'{name}.json'
    sidecar.write_text(json.dumps(passport, ensure_ascii=False, indent=2),
                       encoding='utf-8')
    ctx.artifact(sidecar, kind='passport', step='save')

    pp = ctx.run_dir / 'dataset.json'
    pp.write_text(json.dumps(passport, ensure_ascii=False, indent=2), encoding='utf-8')
    ctx.artifact(pp, kind='passport', step='save')
    return {'dataset_path': path, 'passport': passport}


# ---------------------------------------------------------------- конвеєр

STEPS = [
    Step(StepSpec('read', 'Reading the file',
                  'CSV, TSV or Excel; encoding and delimiter are detected',
                  requires=(), produces=('raw',), group=GROUP_CHECK), step_read),
    Step(StepSpec('detect', 'Field detection',
                  'finds the structure, label and name columns by a list of '
                  'accepted column names',
                  requires=('raw',), produces=('columns',), group=GROUP_CHECK),
         step_detect),
    Step(StepSpec('labels', 'Label normalisation',
                  'class markers are converted to 0/1; rows whose label is not '
                  'recognised are dropped',
                  requires=('raw', 'columns'), produces=('labelled',),
                  group=GROUP_CHECK), step_labels),
    Step(StepSpec('standardize', 'Structure standardisation',
                  'RDKit canonicalisation, salts and mixtures removed — '
                  'exactly as for the reference datasets (§ 2.1.4)',
                  requires=('labelled',), produces=('standardized',),
                  group=GROUP_CHECK), step_standardize),
    Step(StepSpec('deduplicate', 'Deduplication',
                  'identical canonical structures are merged; conflicting labels '
                  'are kept as a finding rather than discarded',
                  requires=('standardized',), produces=('unique',),
                  group=GROUP_CHECK), step_deduplicate),
    Step(StepSpec('composition', 'Composition check',
                  'size within the accepted range, both classes present, balance',
                  requires=('unique',), produces=('labels',), group=GROUP_CHECK),
         step_composition),
    Step(StepSpec('folds', 'Scaffold folds',
                  'split by Murcko scaffolds, so similar structures never '
                  'land in training and validation at once (ADR-0002)',
                  requires=('unique', 'labels'), produces=('table',),
                  group=GROUP_PREPARE), step_folds),
    Step(StepSpec('representations', 'Molecular representations',
                  'ECFP4, physicochemical descriptors, molecular graphs and '
                  'ChemBERTa embeddings — one per base model',
                  requires=('table',), produces=('bundle',),
                  artifacts=('04_feature',), group=GROUP_PREPARE),
         step_representations),
    Step(StepSpec('save', 'Saving the dataset',
                  'the contract table in layer 08_datasets, with a passport '
                  'recording the role, the statistics and the warnings',
                  requires=('table',), produces=('dataset_path', 'passport'),
                  artifacts=('08_datasets/<name>.parquet', 'dataset.json'),
                  group=GROUP_PREPARE), step_save),
]


def build() -> Pipeline:
    return Pipeline(
        'ingest', 'Dataset intake',
        STEPS, inputs=(),
        description='Checks the uploaded file against the requirements, '
                    'canonicalises the structures with the same code that '
                    'prepared the reference datasets, and builds the '
                    'representations the base models need.')
