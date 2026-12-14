"""Застосунок: маршрути API та статика зібраного фронтенду.

Порядок монтування має значення: статика віддається з кореня, тому
монтується **останньою** — інакше вона перехопила б `/api`.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from hepatox_noise.core import Paths, env_versions, load_config, project_root

from .routers import architecture, datasets, figures, model, results, runs

ROOT = project_root()
#: Збірка фронтенду. Кладеться в репозиторій, щоб запуск не вимагав Node.
FRONTEND = ROOT / 'src' / 'webapp' / 'static'

app = FastAPI(title='Діагностика шуму розмітки — веб-система', version='2.0.0',
              description='Завантаження набору, навчання, результати та '
                          'дослідження з пояснювальної записки.')

for r in (architecture.router, datasets.router, figures.router, model.router,
          runs.router, results.router):
    app.include_router(r, prefix='/api')


@app.get('/api/health', tags=['стан'], summary='Стан системи')
def health() -> dict:
    """Чи є навчені моделі й чи доступні шари даних.

    Вкладки питають це першими: без навченої метамоделі діагностика неможлива,
    і сказати про це треба одразу, а не після завантаження набору.
    """
    from hepatox_noise.core import resolve_config

    cfg = load_config(None)
    paths = Paths.from_cfg(cfg)
    meta = paths.models / 'meta_model.joblib'
    inst = paths.models / 'instance_model.joblib'
    return {
        'ok': True,
        # Назву беремо з розвʼязаного шляху, а не з конфігурації: у самій
        # конфігурації її немає, і підставляти «default» означало б показувати
        # неправду, коли сервер запущено зі змінною HEPATOX_PROFILE.
        'profile': resolve_config(None).stem,
        'meta_model': meta.exists(),
        'instance_model': inst.exists(),
        'n_uploaded_datasets': len(list(paths.datasets.glob('*.parquet'))),
        'n_reference_datasets': len(list(paths.primary.glob('*.parquet'))),
        'layers': paths.describe(),
        'versions': env_versions(),
    }


# -------------------------------------------------------------------- статика

class _NoCacheStatic(StaticFiles):
    """Статика без кешування браузером.

    Інтерфейс змінюється разом із системою, і браузер, що віддає збережену
    копію модуля, показує застарілі результати — створюючи хибне враження, ніби
    зміна не подіяла. Для локального застосунку вартість повторного
    завантаження незначна.
    """

    async def get_response(self, path: str, scope):
        r = await super().get_response(path, scope)
        r.headers['Cache-Control'] = 'no-store, must-revalidate'
        return r


def _index() -> Path | None:
    p = FRONTEND / 'index.html'
    return p if p.exists() else None


if (FRONTEND / 'assets').exists():
    app.mount('/assets', _NoCacheStatic(directory=FRONTEND / 'assets'),
              name='app-assets')


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def index() -> HTMLResponse:
    p = _index()
    if p is None:
        return HTMLResponse(
            '<!doctype html><html lang="uk"><meta charset="utf-8">'
            '<title>Інтерфейс не зібрано</title>'
            '<body style="font:16px/1.6 system-ui;max-width:40em;margin:4em auto">'
            '<h1>The interface is not built</h1>'
            '<p>Build the frontend: <code>make web-build</code> — or run it '
            'in development mode: <code>make web-dev</code>.</p>'
            '<p>The API is already up: <a href="/docs">/docs</a>, '
            '<a href="/api/health">/api/health</a>.</p>'
            '</body></html>', status_code=503)
    return HTMLResponse(p.read_text(encoding='utf-8'),
                        headers={'Cache-Control': 'no-store, must-revalidate'})


@app.get('/{path:path}', include_in_schema=False)
def spa(path: str):
    """Будь-який інший шлях віддає сторінку застосунку.

    Потрібне для навігації за адресою: перезавантаження сторінки на
    `/results/<прогін>` мусить відкрити застосунок, а не дати 404.
    """
    candidate = FRONTEND / path
    if path and candidate.is_file():
        return FileResponse(candidate, headers={'Cache-Control': 'no-store'})
    return index()
