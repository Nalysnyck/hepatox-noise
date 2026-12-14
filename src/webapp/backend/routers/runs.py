"""Прогони: запуск, стан, потік подій.

Події віддаються двома способами. `GET /runs/{id}/events` — звичайний запит
«усе після номера N»: ним користується клієнт після повторного з'єднання і
ним зручно перевіряти систему з командного рядка. `GET /runs/{id}/stream` —
потік SSE: браузер тримає одне з'єднання й отримує події в міру появи.

Обидва спираються на нумерацію подій, тому обрив з'єднання не втрачає нічого:
клієнт просить продовження з останнього отриманого номера.
"""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from hepatox_noise.core import Paths, load_config
from hepatox_noise.models import registry
from hepatox_noise.pipelines import REGISTRY
from hepatox_noise.pipelines.runner import list_runs, run_events, run_summary

from ..jobs import MANAGER
from ..schemas import EventOut, RunOut

router = APIRouter(tags=['прогони'])

#: Пауза між опитуваннями буфера подій у потоці SSE.
POLL_S = 0.25
#: Як часто надсилати коментар-підтримку, щоб проксі не закрив з'єднання.
KEEPALIVE_S = 15.0


class StartRun(BaseModel):
    pipeline: str
    params: dict = {}
    only: list[str] | None = None


@router.post('/runs', response_model=RunOut, status_code=202,
             summary='Запустити конвеєр')
def start(req: StartRun) -> dict:
    if req.pipeline not in REGISTRY:
        raise HTTPException(404, f'unknown pipeline "{req.pipeline}"; '
                                 f'available: {", ".join(sorted(REGISTRY))}')
    if req.pipeline == 'ingest':
        raise HTTPException(400, 'dataset intake is started through '
                                 'POST /api/datasets together with the file')
    params = dict(req.params)
    cfg = load_config(None)
    paths = Paths.from_cfg(cfg)

    if req.pipeline == 'diagnose':
        if not params.get('dataset'):
            raise HTTPException(400, 'diagnosis needs the dataset parameter')
        # Відмовляємо одразу, а не даємо прогону впасти на кроці завантаження
        # моделі: інакше користувач чекає, бачить «збій» і мусить читати
        # журнал, щоб дізнатися те, що відомо наперед.
        if not registry.is_trained(paths.models):
            raise HTTPException(
                409, 'no trained model: train first')
        pinned = (registry.read_pin(paths.models) or {}).get('datasets') or []
        name = str(params['dataset'])
        if name in pinned:
            raise HTTPException(
                409, f'dataset "{name}" was part of this model\'s training set: '
                     f'an estimate on its own training data means nothing')

    if req.pipeline == 'evaluate' and not registry.is_trained(paths.models):
        raise HTTPException(409, 'no trained model: there is nothing to evaluate')

    try:
        job = MANAGER.start(req.pipeline, cfg, params, only=req.only)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return job.snapshot()


@router.get('/runs', response_model=list[RunOut], summary='Прогони цього сеансу')
def runs() -> list[dict]:
    return MANAGER.list()


@router.get('/runs/history', summary='Прогони на диску, зі старих сеансів')
def history(limit: int = 50) -> list[dict]:
    return list_runs(Paths.from_cfg(load_config(None)), limit=limit)


@router.get('/runs/{run_id}', response_model=RunOut, summary='Стан прогону')
def run(run_id: str) -> dict:
    job = MANAGER.get(run_id)
    if job is not None:
        return job.snapshot()
    # прогін зі старого сеансу: стан лежить у його каталозі
    for rec in list_runs(Paths.from_cfg(load_config(None)), limit=200):
        if rec.get('run_id') == run_id:
            return {'run_id': run_id, 'pipeline': rec.get('pipeline', '?'),
                    'status': 'ok' if rec.get('status') == 'ok' else 'failed',
                    'error': None if rec.get('status') == 'ok' else rec.get('status'),
                    'started_at': 0.0, 'finished_at': None, 'elapsed_s': 0.0,
                    'last_seq': int(rec.get('events', 0) or 0),
                    'params': rec.get('params', {})}
    raise HTTPException(404, 'run not found')


@router.get('/runs/{run_id}/events', response_model=list[EventOut],
            summary='Події прогону після вказаного номера')
def events(run_id: str, since: int = 0, limit: int = 2000) -> list[dict]:
    job = MANAGER.get(run_id)
    if job is not None:
        return [e.to_json() for e in job.since(since)][:limit]
    evs = run_events(Paths.from_cfg(load_config(None)), run_id, since=since)
    if not evs:
        raise HTTPException(404, 'no events found for this run')
    return evs[:limit]


@router.post('/runs/{run_id}/cancel', summary='Скасувати прогін')
def cancel(run_id: str) -> dict:
    # Розрізняємо два випадки, бо «не активний» нічого не пояснює: прогін
    # цього процесу, що вже завершився, і прогін, якого процес не знає —
    # зазвичай сторінка, відкрита до перезапуску сервера, досі показує
    # ідентифікатор із минулого сеансу.
    job = MANAGER.get(run_id)
    if job is None:
        raise HTTPException(
            404, f'this process does not know run "{run_id}": it was started '
                 f'before the server was restarted. Reload the page.')
    if job.status != 'running':
        raise HTTPException(
            409, f'the run already finished with status "{job.status}"')
    MANAGER.cancel(run_id)
    return {'run_id': run_id, 'cancelling': True}


@router.get('/runs/{run_id}/stream', summary='Потік подій прогону (SSE)')
async def stream(run_id: str, since: int = 0) -> StreamingResponse:
    job = MANAGER.get(run_id)
    if job is None:
        raise HTTPException(404, 'run not found; read finished runs from '
                                 'через /events')

    async def gen():
        seq = since
        idle = 0.0
        # Спершу віддаємо все, що вже сталося: клієнт міг підключитися пізно.
        while True:
            batch = job.since(seq)
            if batch:
                for ev in batch:
                    seq = ev.seq
                    yield (f'id: {ev.seq}\nevent: {ev.kind.value}\n'
                           f'data: {json.dumps(ev.to_json(), ensure_ascii=False)}\n\n')
                idle = 0.0
            else:
                if job.status != 'running':
                    yield (f'event: end\ndata: {json.dumps(job.snapshot())}\n\n')
                    return
                await asyncio.sleep(POLL_S)
                idle += POLL_S
                if idle >= KEEPALIVE_S:
                    idle = 0.0
                    yield ': підтримка з\'єднання\n\n'

    return StreamingResponse(gen(), media_type='text/event-stream', headers={
        'Cache-Control': 'no-store',
        # Вимикає буферизацію у проксі: інакше події доходять пачками.
        'X-Accel-Buffering': 'no',
    })


@router.get('/runs/{run_id}/summary', summary='Підсумок прогону')
def summary(run_id: str) -> dict:
    job = MANAGER.get(run_id)
    if job is not None and 'summary' in job.ctx:
        return job.ctx['summary']
    s = run_summary(Paths.from_cfg(load_config(None)), run_id)
    if s is None:
        raise HTTPException(404, 'no summary: the run did not reach the step '
                                 'збереження')
    return s
