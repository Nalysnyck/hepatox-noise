"""Наскрізні засоби: конфігурація, шляхи, середовище виконання.

Пакет не залежить від жодного іншого пакета системи — на нього спираються всі
решта (правило залежностей перевіряє
src/tests/architecture/test_import_rules.py).
"""
from __future__ import annotations

from .config import (Cfg, available_profiles, load_config, resolve_config)
from .paths import ALIASES, LAYERS, ROOT, Paths, project_root
from .runtime import configure_openmp, env_versions, set_seed
from .schema import ConfigError, validate_config

__all__ = [
    'ALIASES', 'LAYERS', 'ROOT', 'Cfg', 'ConfigError', 'Paths',
    'available_profiles', 'configure_openmp', 'env_versions', 'load_config',
    'project_root', 'resolve_config', 'set_seed', 'validate_config',
]
