"""Тести зведеного клінічного корпусу та розкладу за режимом перенесення (ADR-0006)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.analysis import domain_regime as dr
from hepatox_noise.data.sources import clinical_corpus as cc
from hepatox_noise.evaluation import schemes as sp


class _Paths:
    def __init__(self, tmp):
        self.primary = tmp


def _source(name, rows):
    return pd.DataFrame([{
        'name': f'c{i}', 'label_raw': str(lab), 'label': lab, 'ambiguous': False,
        'smiles_raw': smi, 'smiles': smi, 'inchikey': key, 'dataset': name,
    } for i, (key, smi, lab) in enumerate(rows)])


def _write(tmp_path, frames: dict):
    for n, f in frames.items():
        f.to_parquet(tmp_path / f'{n}.parquet', index=False)
    return _Paths(tmp_path)


def test_majority_vote_decides_the_label(tmp_path):
    """Мітка — проста більшість серед джерел, що розмічають сполуку."""
    paths = _write(tmp_path, {
        'dilirank': _source('dilirank', [('K1', 'CCO', 1), ('K2', 'CCN', 0)]),
        'dilist': _source('dilist', [('K1', 'CCO', 1), ('K2', 'CCN', 1)]),
        'dilirank2': _source('dilirank2', [('K1', 'CCO', 0), ('K2', 'CCN', 1)]),
    })
    out = cc.build(None, paths, sources=('dilirank', 'dilist', 'dilirank2'))
    got = out.set_index('inchikey')
    assert got.loc['K1', 'label'] == 1          # 2 з 3 за позитив
    assert got.loc['K2', 'label'] == 1          # 2 з 3 за позитив
    assert not got['ambiguous'].any()


def test_tie_is_marked_ambiguous_not_silently_resolved(tmp_path):
    """Нічия — відсутність консенсусу; її не можна мовчки розв'язати.

    Якби нічию розв'язував пріоритет джерела, сполуки без консенсусу потрапили
    б у корпус як достовірні, а базовий набір за задумом (п. 2.1.6) має бути
    приблизно чистим еталоном.
    """
    paths = _write(tmp_path, {
        'dilirank': _source('dilirank', [('K1', 'CCO', 1)]),
        'dilist': _source('dilist', [('K1', 'CCO', 0)]),
    })
    out = cc.build(None, paths, sources=('dilirank', 'dilist'))
    assert bool(out.set_index('inchikey').loc['K1', 'ambiguous'])


def test_compound_from_a_single_source_is_kept(tmp_path):
    paths = _write(tmp_path, {
        'dilirank': _source('dilirank', [('K1', 'CCO', 1)]),
        'dilist': _source('dilist', [('K2', 'CCN', 0)]),
    })
    out = cc.build(None, paths, sources=('dilirank', 'dilist'))
    assert set(out['inchikey']) == {'K1', 'K2'}
    assert (out['n_sources'] == 1).all()
    assert not out['ambiguous'].any()


def test_duplicate_structures_inside_one_source_count_once(tmp_path):
    """Дубль усередині джерела не має важити як два голоси."""
    paths = _write(tmp_path, {
        'dilirank': _source('dilirank', [('K1', 'CCO', 1), ('K1', 'CCO', 1)]),
        'dilist': _source('dilist', [('K1', 'CCO', 0)]),
    })
    out = cc.build(None, paths, sources=('dilirank', 'dilist'))
    row = out.set_index('inchikey').loc['K1']
    assert int(row['n_sources']) == 2
    assert bool(row['ambiguous'])          # 1:1, а не 2:1


def test_ambiguous_rows_of_sources_are_dropped_before_voting(tmp_path):
    f = _source('dilirank', [('K1', 'CCO', 1)])
    f.loc[0, 'ambiguous'] = True
    paths = _write(tmp_path, {
        'dilirank': f,
        'dilist': _source('dilist', [('K1', 'CCO', 0)]),
    })
    out = cc.build(None, paths, sources=('dilirank', 'dilist'))
    row = out.set_index('inchikey').loc['K1']
    assert int(row['n_sources']) == 1 and int(row['label']) == 0


def test_corpus_belongs_to_the_clinical_family():
    """Шард корпусу має успадкувати родину, інакше `losfo` зіпсується."""
    assert sp.family_of('clinical') == 'clinical'
    assert sp.family_of('clinical__s2of3') == 'clinical'


# ------------------------------------------------------- розклад за режимом

def _meta(datasets, k=4):
    rows = []
    for d in datasets:
        for i in range(k):
            rows.append({'dataset': d, 'noise_type': 'SYM', 'eps_actual': 0.1,
                         'eps_nominal': 0.1, 'uid': f'{d}_{i}'})
    return pd.DataFrame(rows)


def test_regime_flags_a_held_out_family_absent_from_training():
    """Якщо родину відкладеного набору вилучено з навчання — це «поза доменом»."""
    ds = ['dilirank', 'dilirank2', 'tox21_srmmp__s1of3', 'tox21_srmmp__s2of3']
    meta = _meta(ds)
    ov = pd.DataFrame(np.eye(len(ds)), index=ds, columns=ds)
    ov.loc['dilirank', 'dilirank2'] = ov.loc['dilirank2', 'dilirank'] = 0.9
    r = dr.regimes(meta, ov)
    assert r['dilirank'] == dr.OUT_OF_DOMAIN       # єдиний інший клінічний вилучено
    assert r['tox21_srmmp__s1of3'] == dr.IN_DOMAIN


def test_disjoint_shards_keep_every_split_in_domain():
    """Саме те, заради чого зводився корпус: жодного розбиття поза доменом."""
    ds = ['clinical__s1of3', 'clinical__s2of3', 'clinical__s3of3',
          'tox21_srmmp__s1of3', 'tox21_srmmp__s2of3']
    meta = _meta(ds)
    ov = pd.DataFrame(np.eye(len(ds)), index=ds, columns=ds)
    r = dr.regimes(meta, ov)
    assert set(r.values()) == {dr.IN_DOMAIN}


def test_decompose_separates_the_two_regimes():
    ds = ['dilirank', 'dilirank2', 'tox21_srmmp__s1of3', 'tox21_srmmp__s2of3']
    meta = _meta(ds)
    ov = pd.DataFrame(np.eye(len(ds)), index=ds, columns=ds)
    ov.loc['dilirank', 'dilirank2'] = ov.loc['dilirank2', 'dilirank'] = 0.9
    rng = np.random.default_rng(0)
    preds = pd.DataFrame({
        'held_out': np.repeat(ds, 10), 'arch': 'qrf', 'scheme': 'lodo_oe',
        'noise_type': 'SYM', 'type_pred': np.nan,
        'eps_true': rng.uniform(0.05, 0.4, 40),
    })
    preds['eps_hat'] = preds['eps_true'] + 0.001
    preds['eps_lo'] = preds['eps_hat'] - 0.05
    preds['eps_hi'] = preds['eps_hat'] + 0.05
    out = dr.decompose(preds, meta, ov)
    assert set(out['режим']) == {dr.IN_DOMAIN, dr.OUT_OF_DOMAIN}
    assert out['n'].sum() == 40


def test_per_dataset_reports_bias_separately_from_mae():
    """Систематичний зсув і випадковий розкид мають бути розрізнювані."""
    ds = ['a_set', 'b_set']
    meta = _meta(ds)
    ov = pd.DataFrame(np.eye(2), index=ds, columns=ds)
    preds = pd.DataFrame({
        'held_out': np.repeat(ds, 4), 'arch': 'qrf', 'scheme': 'lodo_oe',
        'noise_type': 'SYM', 'type_pred': np.nan,
        'eps_true': [0.1] * 8,
        # a_set: сталий зсув -0.05; b_set: нульовий зсув, той самий |розкид|
        'eps_hat': [0.05] * 4 + [0.05, 0.15, 0.05, 0.15],
        'eps_lo': [0.0] * 8, 'eps_hi': [0.3] * 8,
    })
    g = dr.per_dataset(preds, meta, ov, 'qrf').set_index('held_out')
    assert g.loc['a_set', 'зсув'] == pytest.approx(-0.05)
    assert g.loc['b_set', 'зсув'] == pytest.approx(0.0)
    assert g.loc['a_set', 'mae'] == pytest.approx(g.loc['b_set', 'mae'])


# ------------------------------------- перехресне конформне калібрування ширини

def test_groups_reach_every_model_that_accepts_them():
    """Групи мусять доходити до будь-якої моделі, чий `fit` їх приймає.

    Регресія на справжню ваду: диспетчеризація була прив'язана до конкретного
    класу (`isinstance(model, ConformalizedQuantile)`), тому нова конформна
    архітектура мовчки навчалася без груп — і калібрувалася сама на собі. Ні
    помилки, ні сліду в результатах: вона просто повторювала базову модель.
    """
    import inspect

    from hepatox_noise.models.meta import META_REGRESSORS

    accept = {n for n, c in META_REGRESSORS.items()
              if 'groups' in inspect.signature(c.fit).parameters}
    assert {'cqr', 'cqrf'} <= accept

    src = inspect.getsource(__import__(
        'hepatox_noise.training.meta', fromlist=['_fit_regressor'])._fit_regressor)
    assert 'signature' in src, 'диспетчеризація має бути за сигнатурою, не за класом'


def test_correction_shrinks_an_overwide_interval():
    """Заширокий інтервал має звужуватися, а не лишатися як є."""
    from hepatox_noise.models.meta import CrossConformalForest as C

    y = np.linspace(0.0, 0.4, 50)
    mid = y                               # точна оцінка
    lo, hi = y - 0.2, y + 0.2             # заширокий: покриття 100 %
    s = C._scores(lo, y, hi, mid)
    # поправка 0.9-квантиля дає піввширину E*(hi-lo) = 0 замість 0.2
    E = float(np.sort(s)[int(np.ceil((len(s) + 1) * 0.9)) - 1])
    assert E * 0.4 < 0.2


def test_scores_are_normalised_by_interval_width():
    """Нормування на ширину — суть мультиплікативної поправки.

    Два приклади з однаковим *відносним* відхиленням від центра мають давати
    однакову оцінку, хоч би як відрізнялися абсолютні ширини.
    """
    from hepatox_noise.models.meta import CrossConformalForest as C

    narrow = C._scores(np.array([0.0]), np.array([0.06]), np.array([0.1]),
                       np.array([0.05]))
    wide = C._scores(np.array([0.0]), np.array([0.6]), np.array([1.0]),
                     np.array([0.5]))
    assert narrow[0] == pytest.approx(wide[0])


def test_scores_put_exact_hits_at_the_bottom_not_at_the_quantile():
    """Суть переходу від меж до центра: збіги не мають впливати на квантиль.

    Рівень шуму майже дискретний, тому багато істинних значень збігаються з
    передбаченими. За оцінкою від меж ці збіги лягали рівно на нуль і
    затоплювали 90-й квантиль; за оцінкою від центра вони лежать на самому
    нижньому кінці розподілу.
    """
    from hepatox_noise.models.meta import CrossConformalForest as C

    y = np.array([0.1] * 90 + [0.3] * 10)
    mid = np.full(100, 0.1)               # 90 точних збігів, 10 промахів
    lo, hi = mid - 0.05, mid + 0.05
    s = C._scores(lo, y, hi, mid)
    assert (s[:90] == 0).all()
    assert float(np.quantile(s, 0.9)) > 0, 'квантиль не має тонути в збігах' 


# ------------------------------- крива навчання за кількістю базових наборів

def test_curve_drops_k_values_not_available_to_every_held_out_set():
    """Крива мусить порівнювати однакові склади, інакше вона оманлива.

    Регресія на справжню ваду аналізу: запас навчальних груп різний (8 для
    клінічних шардів, 7 для інструментальних), тому на великих k усереднення
    йшло вже по іншому складу відкладених наборів — і крива показувала спад
    там, де насправді змінився склад, а не якість.
    """
    from hepatox_noise.analysis import group_curve as gc

    rows = []
    for held, kmax in (('a', 3), ('b', 2)):
        for k in range(1, kmax + 1):
            rows.append({'held_out': held, 'k_groups': k, 'repeat': 0,
                         'mae': 0.05, 'r2': 0.5 + 0.1 * k, 'picp': 0.9,
                         'type_bacc': 0.6})
    s = gc.summarize(pd.DataFrame(rows))
    assert list(s['k_groups']) == [1, 2], 'k=3 доступне лише одному набору'
    assert (s['наборів'] == 2).all()


def test_curve_averages_within_a_held_out_set_first():
    """Набір із більшою кількістю повторень не має важити більше."""
    from hepatox_noise.analysis import group_curve as gc

    rows = ([{'held_out': 'a', 'k_groups': 1, 'repeat': r, 'mae': 0.1,
              'r2': 0.0, 'picp': 0.9, 'type_bacc': 0.5} for r in range(9)]
            + [{'held_out': 'b', 'k_groups': 1, 'repeat': 0, 'mae': 0.1,
                'r2': 1.0, 'picp': 0.9, 'type_bacc': 0.5}])
    s = gc.summarize(pd.DataFrame(rows))
    assert float(s['r2'].iloc[0]) == pytest.approx(0.5)


def test_marginal_gain_is_the_step_difference():
    from hepatox_noise.analysis import group_curve as gc

    s = pd.DataFrame({'k_groups': [1, 2, 3], 'r2': [0.2, 0.5, 0.55]})
    g = gc.marginal_gain(s, 'r2')
    assert np.isnan(g['приріст'].iloc[0])
    assert g['приріст'].iloc[1] == pytest.approx(0.3)
    assert g['приріст'].iloc[2] == pytest.approx(0.05)
