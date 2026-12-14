"""Правила, що тримають структуру. Порушення — помилка, не питання смаку.

ADR-0001 задає два правила, які легко порушити непомітно:

2. жоден модуль не будує шлях із рядка — тільки через поля `Paths`;
5. жодного коду з побічними ефектами на рівні модуля.

Обидва були порушені й виявилися лише при перевірці: `parse_livertox.py`
виконував читання й запис файлів **на імпорті**, а `fetch_pubchem.py` тримав
шляхи рядками. Ці тести не дають порушенням повернутися.
"""
from __future__ import annotations

import ast
import re

import pytest

from hepatox_noise.core import LAYERS

# Шляхи до шарів даних дозволено згадувати лише тут.
PATH_EXEMPT = {'core/paths.py'}
# Назви шарів як текст у діаграмах і документації — не шляхи.
TEXT_EXEMPT = {'diagrams.py'}

DATA_PATH = re.compile(r"""['"]data/[0-9a-z_]""")


def _modules(package_root):
    return sorted(p for p in package_root.rglob('*.py')
                  if '__pycache__' not in p.parts)


def _rel(package_root, p):
    return str(p.relative_to(package_root))


def test_no_hardcoded_data_paths(package_root):
    """Шлях, зібраний із рядка, ламається від кожного переміщення каталогу."""
    bad = []
    for p in _modules(package_root):
        rel = _rel(package_root, p)
        if rel in PATH_EXEMPT or p.name in TEXT_EXEMPT:
            continue
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            if DATA_PATH.search(line) and not line.lstrip().startswith('#'):
                bad.append(f'{rel}:{i}: {line.strip()[:90]}')
    assert not bad, ('шляхи до даних треба брати з core.paths.Paths:\n'
                     + '\n'.join(bad))


def test_layer_names_come_from_one_place():
    """Перелік шарів існує в єдиному екземплярі."""
    assert set(LAYERS) == {'external', 'raw', 'interim', 'primary', 'feature',
                           'model_input', 'models', 'reporting', 'experiments',
                           'datasets', 'runs'}


def test_no_module_level_side_effects(package_root):
    """На рівні модуля — лише визначення, імпорти та константи.

    Виклик, що читає або пише файл під час імпорту, робить пакет непридатним
    для використання як бібліотеки: `import` починає залежати від наявності
    даних на диску.
    """
    allowed_calls = {
        'dataclass', 'field', 'Field', 'ConfigDict', 'namedtuple',
        'TypeVar', 'getLogger', 'compile', 'project_root',
        'configure_openmp', 'resolve_config', 'setdefault',
        'environ', 'Path', 'frozenset', 'set', 'dict', 'list',
        'tuple', 'range', 'sorted', 'len', 'property',
        # RDKit друкує попередження про кожну нерозбірливу структуру, а їх у
        # сирих наборах тисячі. Вимкнення журналу — глобальний побічний
        # ефект, і сам по собі він небажаний для бібліотеки, але введення-
        # виведення не виконує, тож під це правило не підпадає. Прибирається
        # разом із переходом на події (фаза 5 плану).
        'DisableLog',
    }
    bad = []
    for p in _modules(package_root):
        rel = _rel(package_root, p)
        tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = node.value.func
                name = getattr(fn, 'id', None) or getattr(fn, 'attr', None)
                if name not in allowed_calls:
                    bad.append(f'{rel}:{node.lineno}: виклик {name}() на рівні модуля')
    assert not bad, '\n'.join(bad)


def test_paths_cover_every_layer(paths):
    """Кожен шар із конвенції має поле в Paths і реально існує після створення."""
    described = paths.describe()
    assert set(described) == set(LAYERS)
    for layer, path in described.items():
        assert path, f'шар {layer} без шляху'


@pytest.mark.parametrize('alias', ['processed', 'meta', 'reports', 'artifacts'])
def test_no_alias_properties_on_paths(paths, alias):
    """Один каталог — одне ім'я.

    Доки `Paths` віддавав `reports` і `reporting` як те саме, у коді жили два
    словники назв для одних каталогів (154 використання старих імен). Старі
    імена лишилися тільки як **ключі конфігурації** — щоб уже написані профілі
    працювали, — і перетворюються на нові в `Paths.from_cfg`.
    """
    assert not hasattr(paths, alias), (
        f'псевдонім `{alias}` повернувся; використовуйте канонічну назву шару')


@pytest.mark.parametrize('old,new', [('processed', 'primary'), ('meta', 'model_input'),
                                     ('reports', 'reporting'), ('artifacts', 'experiments')])
def test_config_keys_still_accept_old_layer_names(old, new, tmp_path):
    """Профіль зі старим ключем шару мусить і далі працювати."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg({'paths': {old: f'data/т_{old}'}})
    assert getattr(p, new).name == f'т_{old}'
