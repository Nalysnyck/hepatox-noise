"""Сумісність: конфігурація та шляхи переїхали в `hepatox_noise.core`.

Модуль лишається з двох причин, і друга з них обов'язкова:

1. `from .config import Cfg, Paths, ...` зустрічається в десятках модулів;
   переписування всіх звернень — окремий крок міграції, не пов'язаний із самою
   зміною.
2. **Збережена метамодель посилається на цей шлях.** `data/06_models/meta_model.joblib`
   (18 МБ, результат півгодинного прогону) містить посилання на
   `hepatox_noise.config`; якби модуль зник, навчену модель не вдалося б
   розпакувати, і її довелося б навчати заново. Перевіряється тестом
   `test_legacy_model_loads`.

Новий код імпортує з `hepatox_noise.core`.
"""
from __future__ import annotations

from .core.config import (Cfg, available_profiles, load_config, resolve_config)
from .core.paths import ALIASES, LAYERS, ROOT, Paths, project_root
from .core.runtime import env_versions, set_seed

# Шлях до профілю за замовчуванням. Раніше — ROOT/'configs'/'default.yaml'.
DEFAULT_CONFIG = resolve_config(None)

__all__ = [
    'ALIASES', 'DEFAULT_CONFIG', 'LAYERS', 'ROOT', 'Cfg', 'Paths',
    'available_profiles', 'env_versions', 'load_config', 'project_root',
    'resolve_config', 'set_seed',
]
