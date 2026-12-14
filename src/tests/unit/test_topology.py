"""Схема моделі, яку показує веб-застосунок, проти пояснювальної записки.

Застосунок підписує групи ознак номерами блоків п. 2.3.2. Якщо хтось додасть
групу чи перенумерує наявні, підпис почне розходитися з текстом, а помітити це
на вигляд неможливо — звідси ці перевірки.
"""
from __future__ import annotations

import pytest

from hepatox_noise.models import topology as tp


def test_блоків_у_записці_дев_ять():
    """У записці сказано «ознаки згруповано в дев'ять блоків»."""
    assert sorted(tp.THESIS_BLOCKS) == list(range(1, 10))


def test_кожна_група_належить_наявному_блоку():
    for b in tp.FEATURE_BLOCKS:
        assert b.thesis_block in tp.THESIS_BLOCKS, b.id


def test_жоден_блок_записки_не_лишився_без_ознак():
    used = {b.thesis_block for b in tp.FEATURE_BLOCKS}
    assert used == set(tp.THESIS_BLOCKS)


def test_блоки_сигнатури_це_сім_вісім_девять():
    """Три блоки-сигнатури додано останніми й кожен відповідає механізму."""
    signature = {b.thesis_block: b.id
                 for b in tp.FEATURE_BLOCKS if b.thesis_block >= 7}
    assert signature == {7: 'cl', 8: 'as', 9: 'ce'}


def test_префікси_груп_унікальні():
    prefixes = [b.prefix for b in tp.FEATURE_BLOCKS]
    assert len(prefixes) == len(set(prefixes))


def test_порядок_груп_не_спадає():
    """Застосунок показує групи в порядку переліку, тож він має бути зростаючим."""
    numbers = [b.thesis_block for b in tp.FEATURE_BLOCKS]
    assert numbers == sorted(numbers)


def test_describe_додає_назву_блоку_записки():
    d = tp.describe(['rel_perf_rf_auroc'])
    for block in d['blocks']:
        assert block['thesis_title'] == tp.THESIS_BLOCKS[block['thesis_block']]


@pytest.mark.parametrize('name,block,model', [
    ('rel_perf_rf_auroc', 'perf', 'rf'),
    ('rel_gap_dmpnn_bacc', 'gap', 'dmpnn'),
    ('rel_dis_var_mean', 'dis', None),
    ('rel_ce_frac', 'ce', None),
])
def test_розбір_назви_ознаки(name, block, model):
    p = tp.parse_feature(name)
    assert p['block'] == block
    assert p['model'] == model


# ------------------------------------------- підписи моделей верхнього рівня

def test_кожна_модель_верхнього_рівня_має_підпис_реалізації():
    """Вкладка «Model & run» показує клас, який навчається, для кожної плитки."""
    for m in tp.META_MODELS:
        assert m.estimator, f'{m.id} без назви реалізації'
        assert '.' in m.estimator, f'{m.id}: очікується повний шлях класу'


@pytest.mark.parametrize('spec', tp.META_MODELS, ids=lambda s: s.id)
def test_meta_estimators_importable(spec):
    """Названий клас мусить існувати саме там, де написано.

    Підпис, що розійшовся з реалізацією, гірший за відсутній: він виглядає
    перевіреним. Тест робить розходження неможливим непомітно.
    """
    import importlib

    module_path, _, cls = spec.estimator.rpartition('.')
    mod = importlib.import_module(module_path)
    assert hasattr(mod, cls), f'{spec.id}: {spec.estimator} не існує'


def test_обгортка_посилається_на_наявну_модель():
    for m in tp.META_MODELS:
        if m.wraps is not None:
            assert m.wraps in tp.META_BY_ID, f'{m.id} обгортає невідому {m.wraps}'


def test_describe_передає_підпис_реалізації_в_інтерфейс():
    by_id = {m['id']: m for m in tp.describe([])['meta_models']}
    assert by_id['cqrf']['estimator'] == (
        'quantile_forest.RandomForestQuantileRegressor')
    assert by_id['cqrf']['wraps'] == 'qrf'
