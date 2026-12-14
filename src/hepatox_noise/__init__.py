"""Система діагностики шуму розмітки в наборах даних гепатотоксичності.

Реалізація розділу 2 пояснювальної записки: п'ятишарова конвеєрна архітектура
(Data -> Noise Injection -> Ensemble -> Feature Extraction -> Meta) та модуль
інтеграції з шумостійким конформним калібруванням.
"""
from __future__ import annotations

from .core.runtime import configure_openmp

# ВАЖЛИВО: викликається до першого імпорту xgboost / lightgbm / torch, бо
# виставляє змінні середовища OpenMP (подробиці — в docstring функції).
# Пакет `core` навмисно не тягне numpy на рівні модуля, тому цей порядок
# лишається коректним.
configure_openmp()

# Порядок імпорту також фіксується: xgboost/lightgbm перед torch.
try:
    import xgboost as _xgboost  # noqa: F401
    import lightgbm as _lightgbm  # noqa: F401
except ImportError:  # pragma: no cover - бібліотеки опціональні для частини етапів
    pass

__version__ = '1.0.0'
