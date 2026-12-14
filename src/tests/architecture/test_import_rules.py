"""Правило залежностей: пакет імпортує лише те, що нижче за нього.

Навіщо. До переструктурування залежності йшли в обидва боки: `data` знав про
моделі (набір сам збирав пакети графів для D-MPNN), а `models` — про шар
даних. Такий цикл означає, що жодну з двох частин не можна ні зрозуміти, ні
перевірити окремо, і що порядок імпорту починає впливати на працездатність.

Порядок шарів відповідає методології розробки моделі: дані -> підготовка ->
шум -> моделі -> ознаки -> оцінювання -> навчання -> застосування -> звіти.
Дослідження (`analysis`) лежать **над** конвеєром: вони запускають повні
прогони, тому їм дозволено все нижче.

Тест читає імпорти статично (`ast`), не виконуючи код, тому ловить і ліниві
імпорти всередині функцій — саме там і трималися дві поломки, яких не бачили
звичайні тести.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict

import pytest

# Знизу вгору. Індекс = дозволена глибина залежностей.
LAYERS = [
    'core',           # шляхи, конфігурація, метрики, середовище
    'preprocessing',  # канонізація структур, каркасні згортки
    'noise',          # механізми внесення шуму
    'data',           # представлення, набори, первинні джерела
    'ingestion',      # приймання набору від користувача
    'models',         # визначення моделей обох рівнів
    'features',       # поведінкові ознаки
    'evaluation',     # схеми, метрики, конформні інтервали
    'training',       # навчання і відбір архітектури
    'inference',      # застосування навченого
    'analysis',       # дослідження з пояснювальної записки
    'reporting',      # звіти та діаграми
    'pipelines',      # оркестрація: складає кроки з усього нижчого
]
RANK = {name: i for i, name in enumerate(LAYERS)}

# `meta` — пакет сумісності для pickle, шаром не є (див. meta/models.py).
COMPAT = {'meta'}
ROOT = '«корінь»'   # cli.py, config.py, __init__.py — над усім


def _layer(package_root, path):
    rel = path.relative_to(package_root).parts
    return rel[0] if len(rel) > 1 else ROOT


def _owner(package_root, dotted):
    """Якому шару належить модуль `hepatox_noise.X...`."""
    parts = dotted.split('.')
    if len(parts) > 1 and (parts[1] in RANK or parts[1] in COMPAT):
        return parts[1]
    return ROOT


def _edges(package_root):
    """Усі внутрішні залежності між шарами: (звідки, куди) -> кількість."""
    src = package_root.parent
    out: dict[str, Counter] = defaultdict(Counter)
    where: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in sorted(package_root.rglob('*.py')):
        if '__pycache__' in p.parts:
            continue
        rel = p.relative_to(package_root)
        me = _layer(package_root, p)
        mypkg = 'hepatox_noise' + ('.' + '.'.join(rel.parts[:-1]) if len(rel.parts) > 1 else '')
        tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                pp = mypkg.split('.')
                base = '.'.join(pp[:max(1, len(pp) - node.level + 1)])
                mod = base + ('.' + node.module if node.module else '')
            elif (node.module or '').startswith('hepatox_noise'):
                mod = node.module
            else:
                continue
            for alias in node.names:
                full = f'{mod}.{alias.name}'
                fs = src / full.replace('.', '/')
                target = _owner(package_root, full if fs.with_suffix('.py').exists()
                                or fs.is_dir() else mod)
                if target == me:
                    continue
                out[me][target] += 1
                where[(me, target)].append(f'{rel}:{node.lineno}')
    return out, where


@pytest.fixture(scope='module')
def graph(package_root):
    return _edges(package_root)


def test_every_package_is_a_known_layer(package_root):
    found = {p.name for p in package_root.iterdir()
             if p.is_dir() and p.name != '__pycache__'}
    unknown = found - set(RANK) - COMPAT
    assert not unknown, (f'нові пакети {sorted(unknown)} не вписані в порядок шарів; '
                         'додайте їх у LAYERS із обґрунтуванням місця')


def test_dependencies_point_downwards(graph):
    """Залежність угору або вбік означає цикл між шарами."""
    edges, where = graph
    bad = []
    for src, targets in edges.items():
        if src in COMPAT or src == ROOT:
            continue          # сумісність і точки входу стоять над усім
        for dst in targets:
            if dst in COMPAT or dst == ROOT:
                continue
            if RANK[dst] >= RANK[src]:
                bad.append(f'{src} -> {dst} ({", ".join(where[(src, dst)][:3])})')
    assert not bad, 'залежності проти порядку шарів:\n' + '\n'.join(bad)


def test_no_layer_imports_entry_points(graph):
    """Нижчі шари не мають знати про CLI й про модуль сумісності `config`."""
    edges, where = graph
    bad = [f'{src} -> {ROOT} ({", ".join(where[(src, ROOT)][:3])})'
           for src in edges if src not in COMPAT and src != ROOT and ROOT in edges[src]]
    assert not bad, ('шар імпортує модуль верхнього рівня (найчастіше — старий '
                     '`hepatox_noise.config`; потрібен `hepatox_noise.core`):\n'
                     + '\n'.join(bad))


def test_compat_package_only_reexports(graph, package_root):
    """`meta/` існує лише для pickle: він не має власної логіки."""
    edges, _ = graph
    assert set(edges.get('meta', {})) <= {'models'}, \
        'пакет сумісності `meta` мусить лише переекспортувати з `models`'
    for p in (package_root / 'meta').glob('*.py'):
        body = [n for n in ast.parse(p.read_text(encoding='utf-8')).body
                if not isinstance(n, (ast.Import, ast.ImportFrom, ast.Expr, ast.Assign))]
        assert not body, f'{p.name} містить логіку, а не лише переекспорт'


def test_data_and_models_do_not_depend_on_each_other(graph):
    """Окремий тест на цикл, який уже існував і був виправлений.

    Набір даних збирав пакети графів через `..models.base.dmpnn`, а модель
    читала представлення з `..data`. Тепер пакети збирає сама модель через
    `DatasetBundle.memo`, і напрямок залежності один.
    """
    edges, _ = graph
    assert 'models' not in edges.get('data', {}), \
        'шар даних знову залежить від моделей'


def test_pipeline_diagram_matches_pipeline():
    """Схема сценарію (рис. 2.6) мусить перелічувати ті самі кроки, що й конвеєр.

    Схема живе в `reporting`, конвеєр — у `pipelines`, і перший не має права
    імпортувати другий, тож звірити їх у самому коді ніде. Тест — те єдине
    місце, якому доступні обидва шари. Без нього схема розходиться з кодом
    мовчки: саме так крок `drop_training` з'явився в конвеєрі, а на рисунку
    його не було, і помітити це не було чим.
    """
    from hepatox_noise.pipelines.diagnose import build
    from hepatox_noise.reporting.diagrams import STEP_UK

    real = [st.spec.id for st in build().steps]
    drawn = list(STEP_UK)
    assert drawn == real, (
        'схема сценарію розійшлася з конвеєром діагностики.\n'
        f'  у конвеєрі: {real}\n'
        f'  на схемі:   {drawn}\n'
        'Приведіть STEP_UK у reporting/diagrams.py до складу й порядку кроків.')
