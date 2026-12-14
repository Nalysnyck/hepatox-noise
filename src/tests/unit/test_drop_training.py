"""Вилучення сполук, що вже були в навчальних даних (крок `drop_training`).

Перевірки тримають три властивості, кожна з яких уже раз підводила в цьому
проєкті: порівняння йде за структурою, а не за рядком SMILES; залишок, на
якому оцінка не має сенсу, не проходить мовчки; і крок звітує числом, а не
самим фактом, що він відпрацював.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.data import training_overlap as ov


# ----------------------------------------------------------- порівняння ключів

def test_той_самий_ключ_береться_з_колонки():
    t = pd.DataFrame({'smiles': ['CCO', 'CCC'], 'inchikey': ['AAA', 'BBB']})
    assert list(ov.table_keys(t)) == ['AAA', 'BBB']


def test_ключ_рахується_зі_smiles_коли_колонки_немає():
    """Набір користувача приходить без InChI — ключ має обчислитися."""
    t = pd.DataFrame({'smiles': ['CCO', 'c1ccccc1']})
    keys = list(ov.table_keys(t))
    assert all(len(k) > 10 for k in keys)
    assert keys[0] != keys[1]


def test_різні_записи_тієї_самої_сполуки_дають_той_самий_ключ():
    """Саме заради цього порівняння йде за InChI, а не за текстом SMILES."""
    same = ov.table_keys(pd.DataFrame({'smiles': ['C1=CC=CC=C1', 'c1ccccc1']}))
    assert same.iloc[0] == same.iloc[1]


def test_порожня_колонка_inchikey_не_береться_на_віру():
    """Порожній ключ збігся б сам із собою і викинув би пів набору."""
    t = pd.DataFrame({'smiles': ['CCO', 'c1ccccc1'], 'inchikey': ['', '']})
    keys = list(ov.table_keys(t))
    assert all(len(k) > 10 for k in keys)


# ------------------------------------------------------------------- маска

def test_маска_лишає_тільки_невідомі_сполуки():
    t = pd.DataFrame({'smiles': ['CCO', 'CCC'], 'inchikey': ['AAA', 'BBB']})
    m = ov.not_in_training(t, {'AAA'})
    assert list(m) == [False, True]


def test_порожня_навчальна_множина_нічого_не_вилучає():
    t = pd.DataFrame({'smiles': ['CCO'], 'inchikey': ['AAA']})
    assert list(ov.not_in_training(t, set())) == [True]


def test_нерозібрана_структура_лишається():
    """Невідомий ключ не є доказом належності до навчальних даних."""
    t = pd.DataFrame({'smiles': ['не-smiles']})
    assert bool(ov.not_in_training(t, {'AAA'}).iloc[0])


# ------------------------------------------------------------------- крок

class _Bus:
    def __init__(self):
        self.events = []

    def emit(self, kind, message='', **payload):
        self.events.append((str(kind), message, payload))


class _Ctx:
    """Мінімальний контекст: кроку потрібні cfg, paths, шина та стан."""

    def __init__(self, cfg, paths, bundle):
        self.cfg, self.paths = cfg, paths
        self.bus = _Bus()
        self.state = {'bundle': bundle}
        self.params = {}
        self.logs: list[str] = []

    def __getitem__(self, k):
        return self.state[k]

    def __contains__(self, k):
        return k in self.state

    def get(self, k, default=None):
        return self.state.get(k, default)

    def log(self, message, **_kw):
        self.logs.append(message)


def _frame(n: int, seed: int = 0) -> pd.DataFrame:
    """Таблиця з n **різних** сполук і двома класами.

    Різність тут суттєва: крок рахує збіги за канонічним ключем, тож набір із
    повторами перевіряв би не те, що написано в назві тесту.
    """
    tails = ['O', 'N', 'S', 'F', 'Cl', 'Br', 'I', 'C#N', 'C(=O)O', 'C(=O)N',
             'OC', 'NC', 'SC', 'OCC', 'NCC', 'C(F)(F)F', 'C(=O)C', 'N(C)C',
             'OC(C)C', 'SCC']
    rng = np.random.default_rng(seed)
    smiles = ['C' * (i % 20 + 1) + tails[i // 20 % len(tails)] for i in range(n)]
    assert len(set(smiles)) == n, 'генератор дав повтори — тест став би неточним'
    return pd.DataFrame({'smiles': smiles,
                         'label': rng.integers(0, 2, n),
                         'cid': [f'c{i}' for i in range(n)]})


@pytest.fixture
def step(monkeypatch):
    """Крок із підміненим зрізом набору: тут перевіряється відбір, не представлення."""
    from hepatox_noise.data import bundle as bd
    from hepatox_noise.pipelines.diagnose import step_drop_training

    monkeypatch.setattr(
        bd, 'subset_bundle',
        lambda b, keep, cfg, name=None: _FakeBundle(b.table.iloc[keep], name or b.name))
    return step_drop_training


def test_без_навчальних_джерел_набір_лишається_як_є(step, cfg, paths, monkeypatch):
    """Якщо перетин неможливо встановити, крок не вигадує вилучень."""
    monkeypatch.setattr('hepatox_noise.data.training_overlap.training_keys',
                        lambda c, p: set())
    bundle = _FakeBundle(_frame(200))
    ctx = _Ctx(cfg, paths, bundle)
    out = step(ctx)
    assert out['bundle'] is bundle
    assert out['dedup']['checked'] is False


def test_залишок_нижче_мінімуму_не_дає_оцінки(step, cfg, paths, monkeypatch):
    """Оцінка для 3 сполук була б числом без підстав — краще відмовити."""
    table = _frame(200)
    keys = list(ov.table_keys(table))
    monkeypatch.setattr('hepatox_noise.data.training_overlap.training_keys',
                        lambda c, p: set(keys[3:]))
    ctx = _Ctx(cfg, paths, _FakeBundle(table))
    with pytest.raises(ValueError, match='not diagnosable'):
        step(ctx)


def test_повний_перетин_відмовляє_зрозуміло(step, cfg, paths, monkeypatch):
    table = _frame(200)
    monkeypatch.setattr('hepatox_noise.data.training_overlap.training_keys',
                        lambda c, p: set(ov.table_keys(table)))
    ctx = _Ctx(cfg, paths, _FakeBundle(table))
    with pytest.raises(ValueError, match='nothing remains to diagnose'):
        step(ctx)


def test_крок_звітує_скільки_лишилося(step, cfg, paths, monkeypatch):
    """Користувач має побачити число, а не сам факт, що крок відпрацював."""
    table = _frame(400)
    keys = list(ov.table_keys(table))
    monkeypatch.setattr('hepatox_noise.data.training_overlap.training_keys',
                        lambda c, p: set(keys[:100]))
    ctx = _Ctx(cfg, paths, _FakeBundle(table))
    out = step(ctx)
    assert out['dedup']['n_before'] == 400
    assert out['dedup']['n_dropped'] == 100
    assert out['dedup']['n_kept'] == 300
    assert len(out['bundle'].table) == 300
    said = ' '.join(m for _k, m, _p in ctx.bus.events)
    assert '100 of 400' in said and '300 remain' in said


def test_без_перетину_набір_не_ріжеться(step, cfg, paths, monkeypatch):
    monkeypatch.setattr('hepatox_noise.data.training_overlap.training_keys',
                        lambda c, p: {'KEY-NOT-HERE'})
    bundle = _FakeBundle(_frame(200))
    ctx = _Ctx(cfg, paths, bundle)
    out = step(ctx)
    assert out['bundle'] is bundle
    assert out['dedup']['n_dropped'] == 0


class _FakeBundle:
    """Підміна DatasetBundle: крокові потрібна лише таблиця."""

    def __init__(self, table: pd.DataFrame, name: str = 'fake'):
        self.name = name
        self.table = table.reset_index(drop=True)
