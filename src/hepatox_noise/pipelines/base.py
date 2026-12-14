"""Каркас сиквенційної обробки: крок, конвеєр, контекст.

Навіщо. Послідовність обробки раніше існувала у двох несумісних виглядах:
як порядок цілей у `Makefile` і як порядок викликів усередині функцій. Ніде
не було опису, який можна **прочитати програмно** — тому веб не міг показати
кроки, а перевірити, що крок не читає того, чого ще ніхто не створив, можна
було лише запустивши весь прогін.

Тут конвеєр описує себе сам:

* кожен крок оголошує, **що йому потрібно** і **що він дає** (`StepSpec`);
* `Pipeline` перевіряє цей опис при створенні, а не під час прогону: крок, що
  просить неіснуючий вхід, не дає конвеєрові навіть зібратися;
* виконання віддає хід через шину подій, тож веб і термінал бачать те саме.

Кроки не знають ні про веб, ні про шину: вони отримують `Context` і повертають
словник результатів. Через це той самий конвеєр запускається з CLI, з
веб-застосунку і з тесту без змін.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..core import Cfg, Paths
from ..core.events import EventBus, Kind


@dataclass(frozen=True)
class StepSpec:
    """Опис кроку — те, що видно у веб-застосунку до запуску."""

    id: str
    title: str
    description: str
    requires: tuple[str, ...] = ()      # ключі контексту, потрібні на вході
    produces: tuple[str, ...] = ()      # ключі контексту, які крок додає
    artifacts: tuple[str, ...] = ()     # які файли з'являються (шар/шаблон імені)
    group: str = ''                     # етап конвеєра, для групування у схемі
    optional: bool = False              # чи можна пропустити без зриву конвеєра

    def to_json(self) -> dict[str, Any]:
        return {'id': self.id, 'title': self.title, 'description': self.description,
                'requires': list(self.requires), 'produces': list(self.produces),
                'artifacts': list(self.artifacts), 'group': self.group,
                'optional': self.optional}


@dataclass
class Context:
    """Стан одного прогону: конфігурація, шляхи, шина подій і результати кроків.

    `state` — єдине місце, через яке кроки передають дані одне одному. Ключі
    оголошені в `StepSpec.produces`, тому зв'язки між кроками видно з опису,
    а не лише з читання тіл функцій.
    """

    cfg: Cfg
    paths: Paths
    bus: EventBus
    run_id: str
    run_dir: Path
    state: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False

    def __getitem__(self, key: str) -> Any:
        return self.state[key]

    def __contains__(self, key: str) -> bool:
        return key in self.state

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def progress(self, step: str, done: int, total: int, message: str = '') -> None:
        """Повідомляє про хід усередині кроку (ітерації, згортки, набори)."""
        self.bus.emit(Kind.STEP_PROGRESS, message, step=step,
                      done=done, total=total,
                      fraction=(done / total if total else 0.0))

    def log(self, message: str, step: str | None = None) -> None:
        self.bus.emit(Kind.LOG, message, step=step)

    def artifact(self, path: Path, kind: str = '', step: str | None = None) -> None:
        self.bus.emit(Kind.ARTIFACT, str(path), step=step,
                      path=str(path), artifact_kind=kind)


StepFn = Callable[[Context], dict[str, Any] | None]


@dataclass(frozen=True)
class Step:
    """Крок = опис + функція. Функція повертає те, що оголошено в `produces`."""

    spec: StepSpec
    fn: StepFn
    # Чи вже зроблено: дає змогу пропустити крок, результат якого є на диску.
    is_done: Callable[[Context], bool] | None = None

    @property
    def id(self) -> str:
        return self.spec.id


class PipelineError(RuntimeError):
    """Помилка самого конвеєра: неузгоджений опис або збій кроку."""


class Pipeline:
    """Послідовність кроків із перевіреним описом зв'язків.

    Перевірка відбувається в конструкторі. Це свідомо: конвеєр із кроком, що
    просить неіснуючий вхід, не має запускатися взагалі — інакше про помилку
    дізнаються через півгодини обчислень, на середині.
    """

    def __init__(self, id: str, title: str, steps: Sequence[Step],
                 inputs: Iterable[str] = (), description: str = '') -> None:
        self.id = id
        self.title = title
        self.description = description
        self.steps = list(steps)
        self.inputs = tuple(inputs)
        self._validate()

    # ------------------------------------------------------------- перевірка

    def _validate(self) -> None:
        seen = set(self.inputs)
        ids: set[str] = set()
        for s in self.steps:
            if s.id in ids:
                raise PipelineError(f'step "{s.id}" is declared twice')
            ids.add(s.id)
            missing = [r for r in s.spec.requires if r not in seen]
            if missing:
                raise PipelineError(
                    f'step "{s.id}" needs {missing}, but nothing before it produces '
                    f'that; available: {sorted(seen) or "nothing"}')
            seen |= set(s.spec.produces)
        unused = [p for s in self.steps for p in s.spec.produces
                  if not any(p in t.spec.requires for t in self.steps)]
        self.terminal_outputs = tuple(unused)

    # --------------------------------------------------------------- опис

    def to_json(self) -> dict[str, Any]:
        """Схема конвеєра для веб-застосунку — доступна до запуску."""
        groups: list[dict[str, Any]] = []
        for s in self.steps:
            g = s.spec.group or ''
            if not groups or groups[-1]['id'] != g:
                groups.append({'id': g, 'title': g, 'steps': []})
            groups[-1]['steps'].append(s.spec.to_json())
        return {'id': self.id, 'title': self.title, 'description': self.description,
                'inputs': list(self.inputs),
                'steps': [s.spec.to_json() for s in self.steps],
                'groups': groups,
                'outputs': list(self.terminal_outputs)}

    # ------------------------------------------------------------ виконання

    def run(self, ctx: Context, only: Iterable[str] | None = None) -> Context:
        """Виконує кроки по порядку, повідомляючи про хід через шину.

        `only` обмежує прогін переліком кроків — для повторного запуску
        одного етапу без решти.
        """
        chosen = [s for s in self.steps if only is None or s.id in set(only)]
        ctx.bus.emit(Kind.RUN_STARTED, f'{self.title}: {len(chosen)} steps',
                     pipeline=self.id, steps=[s.id for s in chosen],
                     schema=self.to_json())
        t_run = time.time()
        try:
            for i, step in enumerate(chosen):
                if ctx.cancelled:
                    ctx.bus.emit(Kind.RUN_FAILED, 'run cancelled',
                                 pipeline=self.id)
                    return ctx
                self._run_step(ctx, step, i, len(chosen))
        except Exception as e:
            ctx.bus.emit(Kind.RUN_FAILED, f'{type(e).__name__}: {e}',
                         pipeline=self.id, traceback=traceback.format_exc())
            raise
        ctx.bus.emit(Kind.RUN_FINISHED,
                     f'done in {time.time() - t_run:.1f} s',
                     pipeline=self.id, elapsed_s=round(time.time() - t_run, 2))
        return ctx

    def _run_step(self, ctx: Context, step: Step, index: int, total: int) -> None:
        spec = step.spec
        if step.is_done is not None and step.is_done(ctx):
            ctx.bus.emit(Kind.STEP_SKIPPED, 'already done — the existing result was taken',
                         step=spec.id, index=index, total=total)
            return
        ctx.bus.emit(Kind.STEP_STARTED, spec.title, step=spec.id,
                     index=index, total=total, description=spec.description)
        t0 = time.time()
        try:
            produced = step.fn(ctx) or {}
        except Exception as e:
            ctx.bus.emit(Kind.STEP_FAILED, f'{type(e).__name__}: {e}',
                         step=spec.id, traceback=traceback.format_exc())
            if spec.optional:
                return
            raise PipelineError(f'step "{spec.id}" failed: {e}') from e

        missing = [p for p in spec.produces if p not in produced]
        if missing:
            raise PipelineError(
                f'step "{spec.id}" declared {list(spec.produces)}, '
                f'but did not return {missing}')
        ctx.state.update(produced)
        ctx.bus.emit(Kind.STEP_FINISHED, f'{spec.title} — {time.time() - t0:.1f} s',
                     step=spec.id, elapsed_s=round(time.time() - t0, 2),
                     produced=sorted(produced))
