"""Спільні фікстури для всіх груп тестів.

Групи:

* `unit/`         — чисті функції; не читають артефактів із диска;
* `integration/`  — кроки й конвеєри на невеликих фікстурах;
* `contract/`     — API проти схем відповідей;
* `architecture/` — правила, що тримають структуру (імпорти, шляхи, події).
"""
from __future__ import annotations

import pytest

from hepatox_noise.core import Paths, load_config, project_root


@pytest.fixture(scope='session')
def root():
    """Корінь проєкту (за маркером, не за глибиною файлу)."""
    return project_root()


@pytest.fixture(scope='session')
def cfg():
    """Профіль швидкої перевірки: невелика сітка, окремі вихідні шари."""
    return load_config('smoke')


@pytest.fixture(scope='session')
def default_cfg():
    """Повна конфігурація — для тестів, що перевіряють самі значення."""
    return load_config('default')


@pytest.fixture(scope='session')
def paths(cfg):
    return Paths.from_cfg(cfg)


@pytest.fixture(scope='session')
def package_root(root):
    return root / 'src' / 'hepatox_noise'
