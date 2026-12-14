"""Події виконання: єдиний канал, яким конвеєр розповідає про свій хід.

Навіщо. Досі хід обчислень існував лише як `print(...)` у 12 модулях: його
бачив той, хто запустив команду в терміналі, і більше ніхто. Веб-застосунок не
міг показати ні поточну ітерацію, ні точність окремої моделі, бо ця інформація
нікуди не записувалася — вона витікала в стандартний вивід і зникала.

Шина подій розв'язує три задачі одночасно:

* **веб** читає події і малює хід виконання, не знаючи нічого про конвеєр;
* **журнал** `events.jsonl` лишається на диску, тому прогін можна розібрати
  після факту — зокрема нічний, який ніхто не бачив;
* **термінал** отримує той самий потік через підписника, що друкує рядки, тож
  поведінка команд CLI не змінюється.

Події **не є** результатами. Результат прогону — артефакти в шарах даних;
подія лише повідомляє, що з ним відбувається. Тому втрата події не псує
обчислень, і підписник не має права їх зупиняти: виняток у підписнику
проглинається (інакше збій відображення зривав би півгодинний прогін).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable


class Kind(str, Enum):
    """Тип події. Значення йдуть у JSON і у веб, тому стабільні."""

    RUN_STARTED = 'run.started'
    RUN_FINISHED = 'run.finished'
    RUN_FAILED = 'run.failed'
    STEP_STARTED = 'step.started'
    STEP_PROGRESS = 'step.progress'      # частка виконаного + людський підпис
    STEP_FINISHED = 'step.finished'
    STEP_SKIPPED = 'step.skipped'        # результат узято з кешу
    STEP_FAILED = 'step.failed'
    MODEL_FOLD = 'model.fold'            # одна модель завершила одну згортку
    MODEL_METRICS = 'model.metrics'      # метрики якості базової моделі
    META_ITERATION = 'meta.iteration'    # ітерація двоетапної процедури
    META_METRICS = 'meta.metrics'        # метрики моделі верхнього рівня
    ARTIFACT = 'artifact'                # записано файл
    LOG = 'log'                          # текстове повідомлення


@dataclass(frozen=True)
class Event:
    kind: Kind
    run_id: str
    step: str | None = None
    message: str = ''
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    seq: int = 0

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d['kind'] = self.kind.value
        return d


Subscriber = Callable[[Event], None]


class EventBus:
    """Розсилає події підписникам і нумерує їх.

    Нумерація потрібна веб-клієнтові: з'єднання може обірватися, і тоді клієнт
    просить «усе після номера N» замість повного переліку.
    """

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._subs: list[Subscriber] = []
        self._log: list[Event] = []
        self._seq = 0
        self._lock = threading.Lock()

    def subscribe(self, fn: Subscriber) -> Subscriber:
        self._subs.append(fn)
        return fn

    def unsubscribe(self, fn: Subscriber) -> None:
        if fn in self._subs:
            self._subs.remove(fn)

    def emit(self, kind: Kind, message: str = '', step: str | None = None,
             **payload: Any) -> Event:
        with self._lock:
            self._seq += 1
            ev = Event(kind=kind, run_id=self.run_id, step=step, message=message,
                       payload=payload, seq=self._seq)
            self._log.append(ev)
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(ev)
            except Exception:
                # Відображення не має права зривати обчислення.
                pass
        return ev

    def since(self, seq: int = 0) -> list[Event]:
        with self._lock:
            return [e for e in self._log if e.seq > seq]

    @property
    def last_seq(self) -> int:
        return self._seq


def jsonl_sink(path: Path) -> Subscriber:
    """Підписник, що дописує події у файл по одній на рядок.

    Файл відкривається на кожну подію: прогін триває годинами, і важливіше
    побачити журнал після аварійного завершення, ніж зекономити на відкриттях.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def sink(ev: Event) -> None:
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(ev.to_json(), ensure_ascii=False) + '\n')

    return sink


def console_sink(printer: Callable[[str], None] = print,
                 kinds: Iterable[Kind] | None = None) -> Subscriber:
    """Підписник для терміналу: зберігає звичний вивід команд CLI."""
    allowed = set(kinds) if kinds else {Kind.STEP_STARTED, Kind.STEP_FINISHED,
                                        Kind.STEP_SKIPPED, Kind.STEP_FAILED,
                                        Kind.RUN_FINISHED, Kind.RUN_FAILED, Kind.LOG}

    def sink(ev: Event) -> None:
        if ev.kind not in allowed or not ev.message:
            return
        prefix = f'[{ev.step}] ' if ev.step else ''
        printer(f'{prefix}{ev.message}')

    return sink


def read_jsonl(path: Path, since: int = 0) -> list[dict[str, Any]]:
    """Читає журнал подій прогону, який уже завершився."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue              # обірваний рядок у кінці аварійно вбитого прогону
        if ev.get('seq', 0) > since:
            out.append(ev)
    return out
