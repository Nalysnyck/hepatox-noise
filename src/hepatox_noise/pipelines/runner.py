"""Запуск конвеєра: каталог прогону, шина подій, журнал на диску.

Один прогін = один каталог у шарі `09_runs`, у якому лежить усе про нього:
журнал подій `events.jsonl`, підсумок, артефакти. Через це прогін можна
розібрати після факту — зокрема такий, що впав уночі й нікому нічого не
показав.

Ідентифікатор прогону містить час і тип конвеєра, тому каталоги сортуються
хронологічно без додаткового індексу.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from ..core import Cfg, Paths, load_config
from ..core.runtime import provenance
from ..core.events import EventBus, Kind, console_sink, jsonl_sink, read_jsonl
from .base import Context, Pipeline

#: Назви, придатні для імені каталогу.
SAFE = re.compile(r'[^0-9A-Za-zа-яА-ЯіїєґІЇЄҐ_-]+')


def new_run_id(pipeline: str) -> str:
    ts = datetime.now().strftime('%Y%m%d-%H%M%S')
    return f'{ts}-{pipeline}-{uuid.uuid4().hex[:6]}'


def safe_name(name: str, fallback: str = 'dataset') -> str:
    """Імена наборів приходять від користувача, а стають частиною шляху."""
    cleaned = SAFE.sub('_', (name or '').strip())[:64].strip('_')
    return cleaned or fallback


def run_dir_of(paths: Paths, run_id: str) -> Path:
    return paths.runs / run_id


def make_context(pipeline: str, cfg: Cfg | None = None, *,
                 params: dict[str, Any] | None = None,
                 run_id: str | None = None,
                 to_console: bool = False,
                 printer: Callable[[str], None] = print) -> Context:
    """Готує контекст прогону: каталог, шина, журнал подій."""
    cfg = cfg if cfg is not None else load_config(None)
    paths = Paths.from_cfg(cfg)
    rid = run_id or new_run_id(pipeline)
    rdir = run_dir_of(paths, rid)
    rdir.mkdir(parents=True, exist_ok=True)

    bus = EventBus(rid)
    bus.subscribe(jsonl_sink(rdir / 'events.jsonl'))
    if to_console:
        bus.subscribe(console_sink(printer))

    ctx = Context(cfg=cfg, paths=paths, bus=bus, run_id=rid, run_dir=rdir,
                  params=dict(params or {}))
    # Паспорт прогону пишемо одразу: якщо прогін упаде на першому ж кроці,
    # лишиться видно, що саме намагалися запустити.
    # `pid` лишається в паспорті, щоб інший процес міг відрізнити прогін, що
    # справді триває, від запису, який ніхто не закрив. Функції, яка це робить
    # автоматично, у цій версії немає: два прогони від 09.12.2026 мають
    # `finished_at` числом, а не рядком ISO, бо їх закривав код, якого в дереві
    # вже не лишилося. Читачі паспорта мусять бути до цього готові —
    # `reporting.registry.run_window` саме так і робить.
    meta = {'run_id': rid, 'pipeline': pipeline,
            'started_at': datetime.now().isoformat(timespec='seconds'),
            'pid': os.getpid(),
            'params': {k: v for k, v in (params or {}).items()
                       if isinstance(v, (str, int, float, bool, list, type(None)))},
            # Паспорт походження, а не лише версії бібліотек: без ідентифікатора
            # коміту твердження «таблиця отримана цим кодом» не має підстави.
            'provenance': provenance(seed=getattr(cfg, 'seed', None))}
    meta['versions'] = meta['provenance']['versions']
    (rdir / 'run.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return ctx


def execute(pipeline: Pipeline, ctx: Context, only: list[str] | None = None) -> Context:
    """Виконує конвеєр і дописує стан у паспорт прогону."""
    status = 'ok'
    try:
        pipeline.run(ctx, only=only)
    except Exception as e:
        status = f'{type(e).__name__}: {e}'
        raise
    finally:
        rp = ctx.run_dir / 'run.json'
        try:
            meta = json.loads(rp.read_text(encoding='utf-8'))
        except Exception:
            meta = {}
        finished = datetime.now()
        started = meta.get('started_at')
        try:
            elapsed = round((finished - datetime.fromisoformat(started)).total_seconds(), 1)
        except Exception:
            elapsed = None
        # Перелік артефактів, які конвеєр оголосив своїми. Кроки вже описують
        # це у `StepSpec.artifacts`, і досі опис нікуди не доходив: реєстр
        # походження мусив угадувати авторство файлу за часом зміни. Тепер
        # прогін сам каже, що створив, і зв'язок «артефакт -> прогін» стає
        # записаним, а не виведеним.
        declared = []
        for st in getattr(pipeline, 'steps', ()) or ():
            spec = getattr(st, 'spec', st)
            declared.extend(getattr(spec, 'artifacts', ()) or ())
        meta.update({'status': status,
                     'artifacts': sorted(set(declared)),
                     'finished_at': finished.isoformat(timespec='seconds'),
                     # Виміряний час прогону: твердження про тривалість навчання
                     # у записці мають брати його звідси, а не з пам'яті.
                     'elapsed_sec': elapsed,
                     'events': ctx.bus.last_seq})
        rp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                      encoding='utf-8')
    return ctx


@contextmanager
def journalled(команда: str, cfg: Cfg | None = None, *,
               artifacts: Sequence[str] = (),
               params: dict[str, Any] | None = None,
               printer: Callable[[str], None] = print) -> Iterator[Context]:
    """Журнал прогону для окремої команди, а не для конвеєра.

    Журнали створював лише `execute`, тому артефакти команд аналізу -
    верифікації генератора, базових методів, парних різниць, паспорта
    джерел - не могли бути прив'язані до жодного прогону. У реєстрі
    походження це давало 45 записів зі зв'язком «не встановлено»: на
    питання «з якого прогону це число» відповіді не було в принципі, а не
    через недогляд.

    Перелік артефактів команда оголошує сама, як і кроки конвеєра: зв'язок
    стає записаним, а не виведеним за часом зміни файла.
    """
    ctx = make_context(команда, cfg, params=params, printer=printer)
    status = 'ok'
    try:
        yield ctx
    except Exception as e:
        status = f'{type(e).__name__}: {e}'
        raise
    finally:
        rp = ctx.run_dir / 'run.json'
        try:
            meta = json.loads(rp.read_text(encoding='utf-8'))
        except Exception:
            meta = {}
        finished = datetime.now()
        try:
            elapsed = round((finished - datetime.fromisoformat(
                meta.get('started_at'))).total_seconds(), 1)
        except Exception:
            elapsed = None
        meta.update({'status': status,
                     'artifacts': sorted(set(artifacts)),
                     'finished_at': finished.isoformat(timespec='seconds'),
                     'elapsed_sec': elapsed,
                     'events': ctx.bus.last_seq})
        rp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                      encoding='utf-8')


# --------------------------------------------------------------- читання прогонів

def list_runs(paths: Paths, limit: int = 50) -> list[dict[str, Any]]:
    """Перелік прогонів, найновіші спершу."""
    if not paths.runs.exists():
        return []
    out = []
    for d in sorted(paths.runs.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        rp = d / 'run.json'
        meta: dict[str, Any] = {'run_id': d.name}
        if rp.exists():
            try:
                meta.update(json.loads(rp.read_text(encoding='utf-8')))
            except Exception:
                meta['status'] = 'corrupt run record'
        sp = d / 'summary.json'
        if sp.exists():
            try:
                meta['summary'] = json.loads(sp.read_text(encoding='utf-8'))
            except Exception:
                pass
        out.append(meta)
        if len(out) >= limit:
            break
    return out


def run_events(paths: Paths, run_id: str, since: int = 0) -> list[dict[str, Any]]:
    """Події завершеного прогону з його журналу."""
    return read_jsonl(run_dir_of(paths, run_id) / 'events.jsonl', since=since)


def run_summary(paths: Paths, run_id: str) -> dict[str, Any] | None:
    p = run_dir_of(paths, run_id) / 'summary.json'
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


__all__ = ['Kind', 'execute', 'list_runs', 'make_context', 'new_run_id',
           'run_dir_of', 'run_events', 'run_summary', 'safe_name']
