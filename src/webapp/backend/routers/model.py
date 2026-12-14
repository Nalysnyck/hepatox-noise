"""Стан навченості: на чому навчено, скидання, історія моделей.

Виділено в окремий роутер, бо це стан **системи**, а не окремого прогону:
він переживає прогони й визначає, що взагалі можна запускати далі.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from hepatox_noise.core import Paths, load_config
from hepatox_noise.data import training_overlap
from hepatox_noise.models import registry

from ..jobs import MANAGER
from ..schemas import ModelStateOut, RunOut

router = APIRouter()


def _paths() -> Paths:
    return Paths.from_cfg(load_config(None))


@router.get('/model', response_model=ModelStateOut,
            summary='Стан навченої моделі')
def model_state() -> dict:
    """Чи є навчена модель, на чому її навчено і скільки є в історії."""
    paths = _paths()
    st = registry.state(paths.models)
    cfg = load_config(None)
    st['reference_datasets'] = list(cfg['data']['base_datasets'])
    return st


@router.get('/model/history', summary='Архів навчених моделей')
def model_history() -> list[dict]:
    """Моделі, перенесені в історію скиданням навченості."""
    return registry.history(_paths().models)


@router.post('/model/reset', summary='Скинути навченість')
def model_reset() -> dict:
    """Переносить поточну модель в історію й знімає прив'язку набору.

    Модель не видаляється: навчання коштує годин, і одна кнопка не повинна
    знищувати його результат. Під час прогону скидання заборонено — інакше
    файли зникли б з-під ніг у того, хто ними зараз користується.
    """
    if MANAGER.active is not None:
        raise HTTPException(
            409, 'зараз виконується прогін: скидання можливе після його '
                 'завершення або скасування')
    res = registry.reset(_paths().models)
    if not res.get('archived'):
        raise HTTPException(404, res.get('reason', 'no trained model'))
    return res


@router.post('/model/restore/{archive_id}', summary='Повернути модель з історії')
def model_restore(archive_id: str) -> dict:
    """Ставить архівну модель на місце поточної, поточну — в історію."""
    if MANAGER.active is not None:
        raise HTTPException(409, 'a run is in progress')
    try:
        return registry.restore(_paths().models, archive_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from None


@router.post('/model/train-reference', response_model=RunOut, status_code=202,
             summary='Навчити на еталонній навчальній вибірці')
def train_reference() -> dict:
    """Навчання на тих самих наборах, що й у прогоні пояснювальної записки.

    Набори беруться з профілю (`data.base_datasets`), а не з аргументів
    запиту: сенс кнопки саме в тому, щоб відтворити методику прогону, а не
    дати вибрати довільний склад.
    """
    paths = _paths()
    if registry.is_trained(paths.models):
        raise HTTPException(
            409, 'модель уже навчена: щоб навчати наново, спершу скиньте '
                 'навченість — поточна модель перейде в історію')
    cfg = load_config(None)
    datasets = list(cfg['data']['base_datasets'])
    try:
        job = MANAGER.start('train', cfg,
                            {'datasets': datasets, 'source': 'reference'})
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return job.snapshot()


@router.post('/model/evaluate-reference', response_model=RunOut, status_code=202,
             summary='Перевірити на еталонних відкладених даних')
def evaluate_reference() -> dict:
    """Міряє похибку там, де справжній рівень шуму відомий."""
    paths = _paths()
    if not registry.is_trained(paths.models):
        raise HTTPException(409, 'no trained model: train first')
    try:
        job = MANAGER.start('evaluate', load_config(None), {})
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return job.snapshot()


@router.get('/methodology', summary='Методика останнього прогону')
def methodology() -> dict:
    """Параметри, за якими система працює з даними, — з конфігурації й моделі.

    Віддається як дані, а не описується текстом у фронтенді: будь-який опис,
    написаний окремо від коду, рано чи пізно розійдеться з тим, що насправді
    виконується, і помітити це на вигляд неможливо.
    """
    import json

    from hepatox_noise.models import topology as tp
    from hepatox_noise.pipelines import describe_all

    cfg = load_config(None)
    paths = Paths.from_cfg(cfg)
    st = registry.state(paths.models)

    noise = cfg['noise']
    n_levels, n_types = len(noise['levels']), len(noise['types'])
    n_repeats = int(noise['repeats'])

    out: dict = {
        'profile': resolve_profile_name(),
        'data': {
            'base_datasets': list(cfg['data']['base_datasets']),
            'n_scaffold_folds': cfg['data'].get('n_scaffold_folds'),
            'max_n': cfg['data'].get('max_n'),
            'ecfp': cfg['data'].get('ecfp', {}),
        },
        'noise': {
            'levels': list(noise['levels']),
            'types': list(noise['types']),
            'repeats': n_repeats,
            'combinations_per_dataset': n_levels * n_types * n_repeats,
            'struct': noise.get('struct', {}),
            'asym': noise.get('asym', {}),
            'idn': noise.get('idn', {}),
        },
        'ensemble': {
            'n_folds': cfg['ensemble'].get('n_folds'),
            'models': [{'id': m.id, 'title': m.title,
                        'representation': m.representation,
                        'family': m.family, 'iterative': m.iterative,
                        'note': m.note} for m in tp.BASE_MODELS],
        },
        'features': {
            'n_features': st['model'].get('n_features'),
            'thesis_blocks': [{'number': n, 'title': t,
                               'groups': [{'id': b.id, 'title': b.title,
                                           'prefix': b.prefix,
                                           'question': b.question,
                                           'per_model': b.per_model}
                                          for b in tp.FEATURE_BLOCKS
                                          if b.thesis_block == n]}
                              for n, t in sorted(tp.THESIS_BLOCKS.items())],
        },
        'upper_level': {
            'candidates': [{'id': m.id, 'title': m.title, 'task': m.task,
                            'output': m.output, 'note': m.note}
                           for m in tp.META_MODELS],
            'chosen': st['model'].get('arch'),
            'alpha_lo': cfg['meta'].get('alpha_lo'),
            'alpha_hi': cfg['meta'].get('alpha_hi'),
        },
        'diagnosis': {
            'two_stage': cfg['diagnose'].get('two_stage', {}),
            'permutations': cfg['diagnose'].get('permutations'),
            'fdr_q': cfg['diagnose'].get('fdr_q'),
            'struct_threshold': cfg['diagnose'].get('struct_threshold'),
        },
        'pipelines': describe_all(),
        'validation': _validation(cfg, paths, st),
        'training_overlap': training_overlap.load(cfg, paths),
        'pinned': st['pinned'],
        'last_evaluation': None,
        'targets': None,
    }

    # Фактичні числа останньої перевірки, якщо вона була.
    for name, key in (('evaluation_last.csv', 'last_evaluation'),
                      ('lodo_summary.csv', 'last_evaluation')):
        p = paths.reporting / name
        if out[key] is None and p.exists():
            import pandas as pd

            df = pd.read_csv(p)
            out[key] = {'source': name,
                        'rows': json.loads(df.to_json(orient='records'))}

    for name in ('evaluation_targets.json', 'meta_targets.json'):
        p = paths.reporting / name
        if out['targets'] is None and p.exists():
            try:
                out['targets'] = {'source': name,
                                  **json.loads(p.read_text(encoding='utf-8'))}
            except (json.JSONDecodeError, OSError):
                pass

    return out


def _validation(cfg, paths, st: dict) -> dict:
    """Фактичні розбиття останнього навчання — не опис схеми, а її результат.

    Описати схему словами мало: саме тут одного разу виявилося, що прогін
    називався `lodo_oe`, а виключав нуль наборів, бо матриця перетину в кеші
    лишилася від іншого складу даних. Тому вкладка показує, що виключено на
    кожному розбитті; порожня колонка виключень при схемі `lodo_oe` видна
    одразу й означає, що захист не спрацював.
    """
    import pandas as pd

    from hepatox_noise.evaluation import schemes as sp

    pin = st.get('pinned') or {}
    scheme = str(pin.get('scheme') or cfg['meta'].get('scheme') or 'lodo_oe')
    out: dict = {'scheme': scheme, 'schemes': list(sp.SCHEMES), 'splits': [],
                 'max_overlap': 0.25}

    p = paths.model_input / 'meta_all.parquet'
    if not p.exists():
        return out
    try:
        meta = pd.read_parquet(p, columns=['dataset'])
    except (OSError, ValueError):
        return out

    ds = sorted(set(meta['dataset'].astype(str)))
    overlap = sp.load_overlap(paths, ds, cfg=cfg) if scheme == 'lodo_oe' else None
    splits = sp.splits(meta, scheme=scheme, overlap=overlap)
    out['splits'] = [{'name': s['name'],
                      'n_train': int(s['train_mask'].sum()),
                      'n_test': int(s['test_mask'].sum()),
                      'excluded': list(s['excluded'])} for s in splits]
    out['n_excluded_total'] = sum(len(s['excluded']) for s in splits)
    return out


def resolve_profile_name() -> str:
    from hepatox_noise.core import resolve_config

    return resolve_config(None).stem
