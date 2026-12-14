"""Завантаження конфігурації: композиція, перевизначення, перевірка (п. 2.4.2).

Конфігурація складається з **компонентів** (`src/configs/components/`) —
по файлу на розділ — і **профілів** (`src/configs/profiles/`), які оголошують
склад і лише відхилення від нього.

До цього чотири конфігурації були повними копіями одна одної: зміна одного
гіперпараметра базової моделі вимагала чотирьох правок, і вони розходилися.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import yaml

from .paths import ROOT
from .schema import ConfigError, validate_config

CONFIG_DIR = ROOT / 'src' / 'configs'
COMPONENTS = CONFIG_DIR / 'components'
PROFILES = CONFIG_DIR / 'profiles'
DEFAULT_PROFILE = 'default'

# Старі шляхи -> профілі. `smoke2.yaml` і `smoke.yaml` були майже тим самим;
# лишився один профіль `smoke` (похідний від smoke2, який і використовувався).
LEGACY_PATHS: dict[str, str] = {
    'configs/default.yaml': 'default',
    'configs/smoke.yaml': 'smoke',
    'configs/smoke2.yaml': 'smoke',
    'configs/convergence.yaml': 'convergence',
}


class Cfg(dict):
    """dict із доступом через точку та шляхи 'a.b.c'."""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Cfg(v) if isinstance(v, dict) else v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split('.'):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return Cfg(node) if isinstance(node, dict) else node


# --------------------------------------------------------------- композиція

def _deep_merge(base: dict, over: dict) -> dict:
    """Глибоке об'єднання словників; списки й скаляри **замінюються**.

    Списки саме замінюються, а не доповнюються: інакше профіль, що задає
    `noise.levels: [0.05, 0.20]`, отримав би ці два рівні на додачу до повної
    сітки з дванадцяти — тобто протилежне до наміру.
    """
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f'no such configuration: {path}')
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f'{path}: a mapping is expected at the top level')
    return data


def _load_composed(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Рекурсивно розгортає `extends` і об'єднує результат."""
    path = path.resolve()
    if path in _seen:
        chain = ' -> '.join(p.name for p in (*_seen, path))
        raise ConfigError(f'circular extends: {chain}')
    data = _read_yaml(path)
    parents = data.pop('extends', []) or []
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list):
        raise ConfigError(f'{path}: extends must be a string or a list')

    merged: dict = {}
    for rel in parents:
        merged = _deep_merge(merged, _load_composed(path.parent / str(rel),
                                                    (*_seen, path)))
    return _deep_merge(merged, data)


# ------------------------------------------------------------ перевизначення

def _parse_scalar(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(data: dict, overrides: list[str] | None) -> dict:
    """`--set data.max_n=500` — одноразова зміна без правки файлів."""
    out = data
    for item in overrides or []:
        if '=' not in item:
            raise ConfigError(f'--set {item!r}: key=value is expected')
        dotted, raw = item.split('=', 1)
        parts = [p for p in dotted.strip().split('.') if p]
        if not parts:
            raise ConfigError(f'--set {item!r}: empty key')
        node = out
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = _parse_scalar(raw)
    return out


# ------------------------------------------------------------------ знаходження

#: Змінна середовища, якою задається профіль, коли його нема кому передати.
PROFILE_ENV = 'HEPATOX_PROFILE'


def resolve_config(spec: str | os.PathLike | None) -> Path:
    """Шлях до профілю за іменем, шляхом або старим розташуванням.

    Коли профіль не вказано, береться `HEPATOX_PROFILE`, а якщо й її немає —
    `default`. Змінна потрібна довгоживучим процесам: веб-сервер запускається
    без аргументів команди, і без неї його неможливо було б спрямувати на
    швидкий профіль для перевірки, не правлячи код.
    """
    if spec is None:
        env = os.environ.get(PROFILE_ENV, '').strip()
        return resolve_config(env) if env else PROFILES / f'{DEFAULT_PROFILE}.yaml'

    text = str(spec)
    norm = text.replace('\\', '/')
    if norm in LEGACY_PATHS:
        name = LEGACY_PATHS[norm]
        warnings.warn(
            f'шлях «{text}» застарів: конфігурації перенесено в src/configs. '
            f'Використовуйте --profile {name} '
            f'(або src/configs/profiles/{name}.yaml).',
            DeprecationWarning, stacklevel=3)
        return PROFILES / f'{name}.yaml'

    p = Path(text)
    if p.suffix in ('.yaml', '.yml'):
        return p if p.is_absolute() else (ROOT / p if (ROOT / p).exists() else p)

    candidate = PROFILES / f'{text}.yaml'
    if candidate.exists():
        return candidate
    known = sorted(q.stem for q in PROFILES.glob('*.yaml'))
    raise ConfigError(f'unknown profile "{text}"; available: {known}')


def load_config(path: str | os.PathLike | None = None,
                overrides: list[str] | None = None,
                validate: bool = True) -> Cfg:
    """Завантажує профіль: композиція -> перевизначення -> перевірка."""
    resolved = resolve_config(path)
    data = _load_composed(resolved)
    data = apply_overrides(data, overrides)
    if validate:
        rel = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved
        validate_config(data, str(rel))
    return Cfg(data)


def available_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILES.glob('*.yaml'))
