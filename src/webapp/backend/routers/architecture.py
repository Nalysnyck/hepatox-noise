"""Схема обробки та архітектура моделі — те, що видно до будь-якого прогону.

Обидві відповіді будуються з опису в коді (`pipelines`, `models.topology`), а не
з окремого файлу для інтерфейсу: інакше схема у вкладці розходилася б із тим,
що насправді виконується.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from hepatox_noise.models import topology as tp
from hepatox_noise import pipelines as pl

from ..schemas import PipelineOut, TopologyOut

router = APIRouter(tags=['архітектура'])


@router.get('/pipelines', response_model=list[PipelineOut],
            summary='Схеми всіх конвеєрів обробки')
def pipelines() -> list[dict]:
    return pl.describe_all()


@router.get('/pipelines/{pipeline_id}', response_model=PipelineOut,
            summary='Схема одного конвеєра')
def pipeline(pipeline_id: str) -> dict:
    try:
        return pl.build(pipeline_id).to_json()
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


@router.get('/topology', response_model=TopologyOut,
            summary='Блоки моделей і ознаки на стрілках')
def topology() -> dict:
    """Схема моделі з фактичними ознаками навченої метамоделі, якщо вона є.

    Без навченої моделі повертається та сама схема без переліку ознак: вкладка
    має бути інформативною й на чистому робочому дереві.
    """
    from hepatox_noise.core import Paths, load_config

    cols: list[str] = []
    arch = None
    try:
        paths = Paths.from_cfg(load_config(None))
        p = paths.models / 'meta_model.joblib'
        if p.exists():
            import joblib

            b = joblib.load(p)
            cols = list(b.get('feature_cols') or [])
            arch = b.get('arch')
    except Exception:
        # Відсутня або несумісна модель не має ламати вкладку зі схемою.
        cols, arch = [], None
    out = tp.describe(cols)
    out['trained'] = bool(cols)
    out['arch'] = arch
    return out


@router.get('/topology/feature/{name}', summary='Розбір назви ознаки')
def feature(name: str) -> dict:
    """До якого блоку й до якої моделі належить ознака.

    Потрібне бічній панелі: вона показує ознаки стрілки «модель -> метамодель»
    і мусить пояснити кожну назву, а не лише перелічити їх.
    """
    parsed = tp.parse_feature(name)
    block = next((b for b in tp.FEATURE_BLOCKS if b.id == parsed['block']), None)
    model = next((m for m in tp.BASE_MODELS if m.id == parsed['model']), None)
    return {**parsed,
            'block_title': block.title if block else None,
            'block_question': block.question if block else None,
            'block_number': block.thesis_block if block else None,
            'block_thesis_title': (tp.THESIS_BLOCKS[block.thesis_block]
                                   if block else None),
            'model_title': model.title if model else 'ансамбль у цілому',
            'normalisation': {'rel': 'відносна до базового профілю (формула 2.1)',
                              'abs': 'абсолютне значення'}.get(parsed['norm'] or '')}
