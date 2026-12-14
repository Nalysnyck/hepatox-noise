"""Результати діагностики: оцінка, черга на перевірку, підозрілі кластери.

Результати читаються з каталогу прогону, а не обчислюються заново. Інакше
числа у вкладці могли б розійтися з числами в журналі прогону — і було б
незрозуміло, яким із них вірити.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from hepatox_noise.core import Paths, load_config
from hepatox_noise.pipelines.runner import run_dir_of

from ..schemas import AuditRowOut, ClusterOut, ResultOut

router = APIRouter(tags=['результати'])


def _paths() -> Paths:
    return Paths.from_cfg(load_config(None))


def _run_dir(run_id: str):
    d = run_dir_of(_paths(), run_id)
    if not d.exists():
        raise HTTPException(404, f'no run named "{run_id}"')
    return d


@router.get('/results', response_model=list[ResultOut],
            summary='Усі завершені діагностики')
def results(limit: int = 50) -> list[dict]:
    paths = _paths()
    if not paths.runs.exists():
        return []
    out = []
    for d in sorted(paths.runs.iterdir(), reverse=True):
        p = d / 'summary.json'
        if not p.exists():
            continue
        try:
            out.append(json.loads(p.read_text(encoding='utf-8')))
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


@router.get('/results/{run_id}', response_model=ResultOut,
            summary='Підсумок однієї діагностики')
def result(run_id: str) -> dict:
    p = _run_dir(run_id) / 'summary.json'
    if not p.exists():
        raise HTTPException(404, 'no summary: the run did not finish')
    return json.loads(p.read_text(encoding='utf-8'))


@router.get('/results/{run_id}/audit', response_model=list[AuditRowOut],
            summary='Черга сполук на перевірку')
def audit(run_id: str, limit: int = Query(200, ge=1, le=5000), offset: int = 0,
          tier: str | None = None, only_flagged: bool = False) -> list[dict]:
    """Ранжований перелік сполук. Фільтри потрібні, бо рядків бувають тисячі."""
    import pandas as pd

    p = _run_dir(run_id) / 'audit.parquet'
    if not p.exists():
        raise HTTPException(404, 'there is no review queue')
    df = pd.read_parquet(p)
    if tier:
        df = df[df['tier'] == tier]
    if only_flagged and 'in_suspicious_cluster' in df.columns:
        df = df[df['in_suspicious_cluster'] == True]  # noqa: E712
    df = df.iloc[offset:offset + limit]
    return json.loads(df.to_json(orient='records'))


@router.get('/results/{run_id}/clusters', response_model=list[ClusterOut],
            summary='Підозрілі кластери подібних структур')
def clusters(run_id: str, only_significant: bool = True) -> list[dict]:
    import pandas as pd

    p = _run_dir(run_id) / 'clusters.csv'
    if not p.exists():
        return []
    df = pd.read_csv(p)
    if only_significant and 'significant' in df.columns:
        df = df[df['significant'] == True]  # noqa: E712
    return json.loads(df.to_json(orient='records'))


@router.get('/results/{run_id}/clusters/{cluster}/members',
            summary='Сполуки одного кластера')
def cluster_members(run_id: str, cluster: int, limit: int = 100) -> list[dict]:
    """Склад кластера з балами підозрілості — для розкриття рядка у вкладці."""
    import pandas as pd

    p = _run_dir(run_id) / 'audit.parquet'
    if not p.exists():
        raise HTTPException(404, 'there is no review queue')
    df = pd.read_parquet(p)
    if 'cluster' not in df.columns:
        raise HTTPException(404, 'clusters were not computed for this run')
    sub = df[df['cluster'] == cluster].head(limit)
    return json.loads(sub.to_json(orient='records'))


@router.get('/results/{run_id}/audit.csv', summary='Черга на перевірку файлом')
def audit_csv(run_id: str) -> Response:
    """Вивантаження для куратора бази даних — поза браузером."""
    import pandas as pd

    p = _run_dir(run_id) / 'audit.parquet'
    if not p.exists():
        raise HTTPException(404, 'there is no review queue')
    csv = pd.read_parquet(p).to_csv(index=False)
    return Response(csv, media_type='text/csv; charset=utf-8', headers={
        'Content-Disposition': f'attachment; filename="audit_{run_id}.csv"'})


@router.get('/molecule.svg', summary='Зображення структури')
def molecule(smiles: str = Query(..., min_length=1, max_length=600)) -> Response:
    """Малює структуру за SMILES. Потрібне переліку сполук у результатах."""
    from hepatox_noise.inference.audit import mol_svg

    svg = mol_svg(smiles)
    if not svg:
        raise HTTPException(422, 'the structure could not be parsed')
    return Response(svg, media_type='image/svg+xml',
                    headers={'Cache-Control': 'public, max-age=86400'})
