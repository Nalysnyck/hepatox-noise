"""Оркестрація: сиквенційні конвеєри системи.

Чотири конвеєри відповідають чотирьом діям користувача:

* `ingest`   — прийняти набір даних і підготувати його;
* `train`    — породити мета-приклади й навчити моделі верхнього рівня;
* `evaluate` — виміряти похибку навченого там, де справжній шум відомий;
* `diagnose` — застосувати навчене до набору й видати перелік підозрілих сполук.

Кожен описує себе (`Pipeline.to_json()`), тому веб-застосунок малює схему
кроків ще до запуску, а під час прогону лише підсвічує поточний крок за
подіями. Кроки нічого не знають ні про веб, ні про CLI.
"""
from __future__ import annotations

from .base import Context, Pipeline, PipelineError, Step, StepSpec

#: Усі конвеєри системи за ідентифікатором.
REGISTRY: dict[str, str] = {
    'ingest': 'hepatox_noise.pipelines.ingest',
    'train': 'hepatox_noise.pipelines.train',
    'evaluate': 'hepatox_noise.pipelines.evaluate',
    'diagnose': 'hepatox_noise.pipelines.diagnose',
}


def build(name: str) -> Pipeline:
    """Збирає конвеєр за іменем. Імпорт відкладений: конвеєри тягнуть важке."""
    import importlib

    if name not in REGISTRY:
        raise KeyError(f'unknown pipeline "{name}"; available: '
                       f'{", ".join(sorted(REGISTRY))}')
    return importlib.import_module(REGISTRY[name]).build()


def describe_all() -> list[dict]:
    """Схеми всіх конвеєрів — для вкладки з послідовністю обробки."""
    return [build(n).to_json() for n in REGISTRY]


__all__ = ['Context', 'Pipeline', 'PipelineError', 'REGISTRY', 'Step', 'StepSpec',
           'build', 'describe_all']
