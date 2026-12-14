"""Таблиці записки, обчислені з артефактів.

Чому ці тести, а не перевірка самих чисел. Числа зміняться з наступним
прогоном — на це генерація й розрахована. Зафіксувати тут 0,0448 означало б
зробити тест новим місцем, де число набране руками, тобто відтворити рівно ту
помилку, від якої генерація й захищає.

Перевіряється інше: формат (кома, прочерк, типографський мінус), збіг схеми
між таблицею й рисунком тієї самої величини, і три конкретні дефекти, які
рецензія знайшла в наборі руками, — щоб вони не повернулися.
"""
from __future__ import annotations

import pandas as pd
import pytest

from hepatox_noise.reporting import figure_data, tables


# ------------------------------------------------------------------ формат

def test_кома_замість_точки():
    assert tables.num(0.0448) == '0,0448'


def test_прочерк_для_відсутніх():
    """§6.8: відсутні дані позначаються прочерком.

    Порожня комірка читається як недогляд, нуль — як виміряне значення.
    """
    assert tables.num(None) == '—'
    assert tables.num(float('nan')) == '—'


def test_мінус_типографський():
    """У записці вже стоїть −0,325 (U+2212); другий знак для того самого
    збив би одноманітність оформлення."""
    assert tables.num(-0.325, 3) == '−' + '0,325'
    assert '-' not in tables.num(-0.325, 3)


def test_знак_для_приростів():
    assert tables.num(0.003, 3, sign=True) == '+0,003'
    assert tables.num(-0.166, 3, sign=True) == '−0,166'


def test_відсотки():
    assert tables.pct(0.0053, 2) == '0,53'


# ------------------------------------------------- узгодженість зі рисунками

def test_схема_одна_для_таблиці_й_рисунка():
    """Рис. 4.7 і табл. 4.6 показують ту саму величину.

    Доти рисунок усереднював усі три схеми перевірки, а таблиця брала лише
    основну: за ε = 0,20 таблиця давала 0,834, рисунок — 0,797. З тексту не
    було видно, яке з двох чисел стосується чого.
    """
    assert figure_data.MAIN_SCHEME == 'lodo_oe'
    assert tables.MAIN_SCHEME is figure_data.MAIN_SCHEME


def test_рисунок_окремої_мітки_фільтрує_схему():
    d = pd.DataFrame({
        'instance_auroc': [0.9, 0.9, 0.1, 0.1],
        'eps': [0.20, 0.20, 0.20, 0.20],
        'noise_type': ['SYM'] * 4,
        'scheme': ['lodo_oe', 'lodo_oe', 'losfo', 'losfo'],
    })
    out = figure_data._f_instance_quality(d)
    assert len(out['rows']) == 1
    assert out['rows'][0]['auroc'] == pytest.approx(0.9), \
        'у середнє потрапила схема, якої в таблиці немає'


def test_рівні_не_зсуваються_округленням():
    """Кошик 0,05 клав рівень 0,02 у кошик із підписом 0.

    Точка 0 читалася як «шуму не внесено», хоч за відсутності внесених
    помилок AUROC щодо маски з одним класом не визначений узагалі.
    """
    d = pd.DataFrame({
        'instance_auroc': [0.7, 0.8],
        'eps': [0.02, 0.48],
        'noise_type': ['SYM', 'SYM'],
        'scheme': ['lodo_oe', 'lodo_oe'],
    })
    levels = {r['level'] for r in figure_data._f_instance_quality(d)['rows']}
    assert levels == {0.02, 0.48}, f'рівні зсунуто округленням: {levels}'


# ------------------------------------------- дефекти, знайдені рецензією

def test_крива_навчання_показує_всі_k(paths, default_cfg):
    """Табл. 4.6 показувала k = 1, 3, 5, 6, 7, а приріст рахувала від
    непоказаних k = 2 і k = 4 — звідси +0,320 проти +0,273."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    if not (p.reporting / 'group_curve.csv').exists():
        pytest.skip('немає group_curve.csv')
    t = tables.build_one(p, 'В.6')
    ks = [int(r[0]) for r in t.rows]
    assert ks == list(range(min(ks), max(ks) + 1)), f'пропущено k: {ks}'
    assert 'від попереднього значення k' in t.note


def test_крива_навчання_повідомляє_про_неповну_сітку(paths, default_cfg):
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    if not (p.reporting / 'group_curve.csv').exists():
        pytest.skip('немає group_curve.csv')
    t = tables.build_one(p, 'В.6')
    assert 'сітка неповна' in t.note, \
        'k із меншою кількістю груп подано як рівноцінний решті'


def test_контроль_без_корекції_окремим_рядком(paths, default_cfg):
    """У табл. 4.8 стовпець «Без корекції» мав два різні значення —
    0,6963 і 0,6353 — бо для двох методів нульова корекція тотожна навчанню
    без корекції, а для двох інших ні."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    if not (p.reporting / 'robustness.parquet').exists():
        pytest.skip('немає robustness.parquet')
    t = tables.build_one(p, '4.8')
    перший = t.rows[0][0]
    assert 'спільний контроль' in перший, 'спільний контроль не виділено'
    assert 'нульова корекція' in t.note


def test_gce_не_втрачено(paths, default_cfg):
    """GCE входив у порівняння, але в таблиці записки його не було."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    if not (p.reporting / 'robustness.parquet').exists():
        pytest.skip('немає robustness.parquet')
    t = tables.build_one(p, '4.8')
    assert any('GCE' in r[0] for r in t.rows)


def test_таблиця_ознак_дає_стілько_рядків_скілько_обіцяє(paths, default_cfg):
    """Назва й проза казали «п'ятнадцять», у таблиці стояло сім."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    if not (p.reporting / 'shap_eps_importance.csv').exists():
        pytest.skip('немає shap_eps_importance.csv')
    t = tables.build_one(p, 'В.7')
    assert len(t.rows) == 15
    assert t.values['ознак_у_таблиці'] == '15'


# ----------------------------------------------------------- примітки й числа

def test_кожна_таблиця_називає_одиницю_усереднення(paths, default_cfg):
    """Рецензія окремо питає, чи метрики усереднені за фолдами, чи за всіма
    прогнозами. Відповідь має стояти під таблицею, а не в коді."""
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    # Корені, не повні форми: примітка пишеться живою мовою, і вимагати
    # від неї точного слова означало б вимагати шаблону.
    слова = ('усереднен', 'середн', 'фолд', 'прогон', 'копі', 'груп')
    # 4.1 і 4.2 описують склад даних, а не агрегують метрики: вимагати від
    # них одиницю усереднення означало б вимагати слова без змісту.
    # Описові таблиці перелічують склад даних, а не усереднені показники,
    # тому одиниці усереднення в них немає.
    описові = {'2.1', '3.2', '3.4', '4.1', '4.2', 'В.2', 'В.3', '4.10',
               'А.1', 'Б.1'}
    зведені = [n for n in tables.BUILDERS if n not in описові]
    for num_ in зведені:
        try:
            t = tables.build_one(p, num_)
        except FileNotFoundError:
            continue
        assert t.note, f'таблиця {num_} без примітки'
        assert any(w in t.note for w in слова), \
            f'таблиця {num_}: примітка не називає одиницю усереднення'


def test_числа_прози_не_порожні(paths, default_cfg):
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    _, values, problems = tables.write_all(p)
    if problems and not values:
        pytest.skip(f'артефактів немає: {problems}')
    assert values, 'жодного числа для прози'
    for k, v in values.items():
        assert v and '{{' not in v, f'ключ {k} має порожнє значення'


def test_tsv_прямокутний(paths, default_cfg):
    from hepatox_noise.core import Paths

    p = Paths.from_cfg(default_cfg)
    for num_ in tables.BUILDERS:
        try:
            t = tables.build_one(p, num_)
        except FileNotFoundError:
            continue
        ширини = {len(r) for r in t.rows}
        assert ширини <= {len(t.header)}, \
            f'таблиця {num_}: рядки різної довжини {ширини} проти {len(t.header)}'


# ------------------------------------------------- паспорт джерел і ключ

def test_правило_бінаризації_відповідає_коду():
    """Правило в паспорті джерела і правило в коді — одне правило.

    Паспорт пишеться словами й читається в записці, код виконується. Якщо
    вони розійдуться, записка описуватиме не те, що відбулося з даними, —
    а це рівно той рід розходження, який рецензія і знайшла в числах.
    """
    from hepatox_noise.preprocessing.standardize import _binarize_dili

    assert _binarize_dili('Most-DILI-Concern') == 1
    assert _binarize_dili('vMost-DILI-Concern') == 1
    assert _binarize_dili('Less-DILI-Concern') == 1
    assert _binarize_dili('vLess-DILI-Concern') == 1
    assert _binarize_dili('No-DILI-Concern') == 0
    assert _binarize_dili('Ambiguous DILI-concern') is None


def test_залежні_джерела_названо():
    """DILIst і DILIrank 2.0 похідні від DILIrank, і це має бути в даних."""
    from hepatox_noise.reporting import sources

    по_ключу = {s.key: s for s in sources.all_sources()}
    assert по_ключу['dilist'].derives_from == ('dilirank',)
    assert по_ключу['dilirank2'].derives_from == ('dilirank',)
    assert 'не є' in sources.dependency_note()


def test_кінцеві_точки_розрізнено():
    """Клінічний ризик і активність в аналізі — різні величини."""
    from hepatox_noise.reporting import sources

    по_ключу = {s.key: s for s in sources.all_sources()}
    assert по_ключу['dilirank'].endpoint == sources.CLINICAL
    assert по_ключу['tox21_srmmp'].endpoint == sources.ASSAY
    assert по_ключу['dilirank'].endpoint != по_ключу['tox21_srmmp'].endpoint


def test_перетин_обчислюється_за_тим_самим_ключем(tmp_path, monkeypatch):
    """Перетин між наборами й дедуплікація в межах джерела — один ключ.

    Доти `compute_overlap` мав тихий перехід на рядок SMILES, бо
    підготовлені таблиці стовпця `inchikey` не несли. Перетин між наборами
    вимірювався за SMILES, дедуплікація — за InChIKey, і підставою всіх
    тверджень про незалежність наборів був перший із двох.
    """
    import inspect

    from hepatox_noise.evaluation import schemes

    src = inspect.getsource(schemes.compute_overlap)
    assert "else 'smiles'" not in src, 'тихий перехід на SMILES повернувся'
    assert 'inchikey' in src


def test_підготовлена_таблиця_несе_ключ():
    """Ключ порівняння структур мусить бути в підготовленій таблиці."""
    import inspect

    from hepatox_noise.data import bundle

    src = inspect.getsource(bundle.prepare_table)
    assert "out['inchikey']" in src
