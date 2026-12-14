"""Фонові прогони: конвеєр виконується в окремому потоці, події йдуть у браузер.

Чому потоком, а не процесом. Прогін ділить з обробником запитів дорогі речі:
навчену метамодель (18 МБ), ембедінги ChemBERTa, представлення наборів.
Окремий процес мусив би або завантажувати їх заново на кожен прогін, або
передавати через серіалізацію — і те, і те дорожче за сам прогін діагностики.
Обчислення тут тримає не Python, а NumPy, PyTorch і LightGBM, які звільняють
GIL, тому потік не блокує відповіді сервера.

Одночасних прогонів свідомо один: усі вони впираються в ті самі ядра, і два
паралельних прогони діагностики просто вдвічі сповільнюють обидва, створюючи
враження, що система зависла.
"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

from hepatox_noise.core import Cfg
from hepatox_noise.core.events import Event, Kind
from hepatox_noise.pipelines import build as build_pipeline
from hepatox_noise.pipelines.base import Context
from hepatox_noise.pipelines.runner import execute, make_context

#: Скільки подій тримати в пам'яті на прогін. Повний журнал лежить на диску.
MAX_BUFFERED = 20000


@dataclass
class Job:
    """Один прогін конвеєра: стан, події, результат."""

    run_id: str
    pipeline: str
    params: dict[str, Any]
    ctx: Context
    status: str = 'running'          # running | ok | failed | cancelled
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    events: list[Event] = field(default_factory=list)
    _done: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> dict[str, Any]:
        return {'run_id': self.run_id, 'pipeline': self.pipeline,
                'status': self.status, 'error': self.error,
                'started_at': self.started_at, 'finished_at': self.finished_at,
                'elapsed_s': round((self.finished_at or time.time()) - self.started_at, 1),
                'last_seq': self.events[-1].seq if self.events else 0,
                'params': {k: v for k, v in self.params.items()
                           if isinstance(v, (str, int, float, bool, type(None)))}}

    def since(self, seq: int = 0) -> list[Event]:
        return [e for e in self.events if e.seq > seq]

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)


class JobManager:
    """Реєстр прогонів. Один активний прогін, решта — історія в пам'яті."""

    def __init__(self, keep: int = 20) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._keep = keep
        self._lock = threading.Lock()
        self._active: str | None = None

    # ------------------------------------------------------------- запуск

    @property
    def active(self) -> Job | None:
        with self._lock:
            return self._jobs.get(self._active) if self._active else None

    def start(self, pipeline: str, cfg: Cfg, params: dict[str, Any],
              only: list[str] | None = None) -> Job:
        with self._lock:
            cur = self._jobs.get(self._active) if self._active else None
            if cur is not None and cur.status == 'running':
                raise RuntimeError(
                    f'run {cur.run_id} ({cur.pipeline}) is still going; '
                    f'wait for it to finish, or cancel it')

        pl = build_pipeline(pipeline)
        ctx = make_context(pipeline, cfg, params=params)
        job = Job(run_id=ctx.run_id, pipeline=pipeline, params=params, ctx=ctx)

        def collect(ev: Event) -> None:
            if len(job.events) < MAX_BUFFERED:
                job.events.append(ev)

        ctx.bus.subscribe(collect)

        def work() -> None:
            try:
                execute(pl, ctx, only=only)
                job.status = 'cancelled' if ctx.cancelled else 'ok'
            except Exception as e:
                # Крок, що зупинився на вимогу, кидає виняток — це єдиний
                # спосіб вийти з його середини. Але для користувача це не
                # збій: він сам про це попросив, і показувати «failed» означало
                # б повідомляти про поломку там, де її немає.
                if ctx.cancelled:
                    job.status = 'cancelled'
                    job.error = None
                    ctx.bus.emit(Kind.RUN_FINISHED, 'run cancelled on request')
                else:
                    job.status = 'failed'
                    job.error = f'{type(e).__name__}: {e}'
                    # Повний слід лишається в журналі прогону, у відповідь не йде.
                    ctx.bus.emit(Kind.RUN_FAILED, job.error,
                                 traceback=traceback.format_exc())
            finally:
                job.finished_at = time.time()
                job._done.set()

        with self._lock:
            self._jobs[job.run_id] = job
            self._order.append(job.run_id)
            self._active = job.run_id
            for stale in self._order[:-self._keep]:
                self._jobs.pop(stale, None)
            self._order = self._order[-self._keep:]

        threading.Thread(target=work, name=f'run-{job.run_id}', daemon=True).start()
        return job

    # -------------------------------------------------------------- доступ

    def get(self, run_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(run_id)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[r].snapshot() for r in reversed(self._order)
                    if r in self._jobs]

    def cancel(self, run_id: str) -> bool:
        """Просить прогін зупинитися після поточного кроку.

        Негайно перервати крок не можна: це означало б убити потік посеред
        навчання моделі, лишивши на диску недописані артефакти.
        """
        job = self.get(run_id)
        if job is None or job.status != 'running':
            return False
        job.ctx.cancelled = True
        job.ctx.log('a cancellation request arrived — stopping after the current step')
        return True


#: Єдиний реєстр на процес.
MANAGER = JobManager()
