"""Керування середовищем виконання: зерна та журнал відтворюваності (п. 2.4.2)."""
from __future__ import annotations

import os
import random

# NumPy навмисно НЕ імпортується на рівні модуля: `configure_openmp` має
# виставити OPENBLAS_NUM_THREADS та інші змінні **до** першого імпорту
# бібліотек лінійної алгебри, інакше вони вже створять власні пули потоків.
# Тому numpy імпортується всередині `set_seed`.

# Бібліотеки, версії яких фіксуються в журналі прогону.
TRACKED = ('numpy', 'pandas', 'rdkit', 'sklearn', 'xgboost', 'lightgbm',
           'torch', 'transformers')


def configure_openmp() -> None:
    """Сумісність рантаймів OpenMP; викликається до імпорту моделей.

    На macOS/arm64 бінарні колеса xgboost та lightgbm лінкуються з системним
    libomp (Homebrew), а torch постачає власну копію OpenMP. Два активних
    рантайми OpenMP в одному процесі призводять до аварійного завершення
    (SIGSEGV) на першій паралельній секції тієї бібліотеки, що завантажилася
    другою. Тому дозволяється співіснування двох копій рантайму і фіксується
    однопотоковий режим: конвеєр розпаралелюється на рівні процесів (за
    базовими наборами), а не потоків, тому обмеження потоків не впливає на
    загальну пропускну здатність.
    """
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(var, '1')


def set_seed(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def env_versions() -> dict[str, str]:
    """Версії бібліотек для журналу відтворюваності (п. 2.4.2)."""
    import platform

    out = {'python': platform.python_version()}
    for mod in TRACKED:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, '__version__', '?')
        except Exception:
            out[mod] = 'n/a'
    return out


# ------------------------------------------------------------------- походження

#: Файли, чий вміст визначає середовище обчислень. Хеш, а не вміст: у паспорті
#: прогону потрібна ознака «те саме чи не те саме», а не сам перелік.
PINNED = ('requirements.lock.txt', 'pyproject.toml')


def _git(*args: str) -> str:
    """Виклик git у каталозі проєкту; порожній рядок, якщо git недоступний."""
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    try:
        r = subprocess.run(('git', '-C', str(root)) + args,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ''
    except Exception:
        return ''


def file_digest(path) -> str:
    """Короткий sha256 вмісту файлу; 'n/a', якщо файлу немає."""
    import hashlib
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return 'n/a'
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def provenance(seed: int | None = None) -> dict[str, object]:
    """Паспорт походження результату: версія коду, середовище, команда запуску.

    Потрібен для одного конкретного твердження: «це число отримано цим кодом».
    Без нього таблиця в записці і код у репозиторії — дві незалежні сутності,
    і вони розходяться тихо. Тому поле `code_dirty` навмисно присутнє: прогін
    на незакоміченому дереві відтворити не можна, і паспорт має це визнавати,
    а не приховувати.
    """
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    rev = _git('rev-parse', 'HEAD')
    dirty = bool(_git('status', '--porcelain'))
    return {
        'code_rev': rev or 'n/a',
        'code_rev_short': rev[:12] if rev else 'n/a',
        'code_dirty': dirty,
        'code_tags': [t for t in _git('tag', '--points-at', 'HEAD').splitlines() if t],
        'code_branch': _git('rev-parse', '--abbrev-ref', 'HEAD') or 'n/a',
        'env_digest': {name: file_digest(root / name) for name in PINNED},
        'command': ' '.join(sys.argv),
        'seed': seed,
        # Обладнання, а не імʼя машини: план доопрацювання вимагає вказувати
        # обладнання для тверджень про час навчання, і саме це тут корисне.
        'hardware': hardware(),
        'versions': env_versions(),
    }


def hardware() -> dict[str, object]:
    """Обладнання прогону — для тверджень про час обчислень."""
    import os
    import platform

    return {
        'platform': platform.platform(terse=True),
        'machine': platform.machine(),
        'processor': platform.processor() or 'n/a',
        'cpu_count': os.cpu_count(),
    }
