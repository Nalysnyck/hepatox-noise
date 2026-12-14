"""Контракт на вхідні дані, аудит розмітки та власний набір з PubChem."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hepatox_noise.core import load_config
from hepatox_noise.ingestion.validate import parse_label, schema, validate_and_prepare
from hepatox_noise.inference.audit import (assign_tiers, audit_summary, build_audit,
                                          mol_svg, top_reasons)

SMILES = ['CC(=O)Nc1ccc(O)cc1', 'CCO', 'c1ccccc1O', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
          'OCC(O)C1OC(=O)C(O)=C1O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',
          'CC(=O)Oc1ccccc1C(=O)O', 'c1ccc2ccccc2c1', 'CCN(CC)CC', 'C1CCNCC1']


@pytest.fixture(scope='module')
def cfg():
    return load_config()


def distinct_smiles(n: int) -> list[str]:
    """n різних коректних структур: чотири гомологічні ряди різної довжини.

    Структури мають бути саме різними, інакше дедуплікація за канонічним SMILES
    згортає набір і перевірки обсягу втрачають сенс.
    """
    out: list[str] = []
    k = 1
    while len(out) < n:
        out += ['C' * k + 'O', 'C' * k + 'N', 'C' * k + 'C(=O)O',
                'c1ccccc1' + 'C' * k]
        k += 1
    return out[:n]


def _csv(rows: int = 200, label_style: str = 'binary', smiles_col: str = 'smiles',
         label_col: str = 'label') -> bytes:
    rng = np.random.default_rng(0)
    smi = distinct_smiles(rows)
    y = rng.integers(0, 2, size=rows)
    if label_style == 'words':
        lab = ['Active' if v else 'Inactive' for v in y]
    elif label_style == 'bool':
        lab = ['true' if v else 'false' for v in y]
    else:
        lab = y
    df = pd.DataFrame({smiles_col: smi, label_col: pd.Series(lab, dtype=object)})
    return df.to_csv(index=False).encode()


# ------------------------------------------------------------------- мітки

@pytest.mark.parametrize('v,expected', [
    (1, 1.0), ('1', 1.0), ('Active', 1.0), ('toxic', 1.0), ('YES', 1.0), ('true', 1.0),
    (0, 0.0), ('0', 0.0), ('Inactive', 0.0), ('no-dili', 0.0), ('FALSE', 0.0),
])
def test_parse_label_known_encodings(v, expected):
    assert parse_label(v) == expected


@pytest.mark.parametrize('v', ['maybe', '', None, 'ambiguous', 2, 0.5, float('nan')])
def test_parse_label_rejects_unknown(v):
    assert np.isnan(parse_label(v))


def test_schema_is_complete():
    s = schema()
    assert {'formats', 'columns', 'size', 'preprocessing', 'requirements'} <= set(s)
    roles = {c['role'] for c in s['columns']}
    assert {'smiles', 'label', 'id'} == roles
    assert next(c for c in s['columns'] if c['role'] == 'smiles')['required']


# -------------------------------------------------------------- валідація

def test_accepts_standard_file(cfg):
    tab, rep = validate_and_prepare(_csv(220), 'x.csv', cfg)
    assert rep.ok and tab is not None
    assert list(tab.columns) == ['cid', 'name', 'smiles', 'label', 'scaffold_fold']
    assert rep.stats['n_final'] == len(tab)
    assert set(tab['label'].unique()) <= {0, 1}


def test_detects_nonstandard_column_names(cfg):
    tab, rep = validate_and_prepare(_csv(220, 'words', 'structure', 'Hepatotoxicity'),
                                    'x.csv', cfg)
    assert rep.ok
    assert rep.detected['smiles_column'] == 'structure'
    assert rep.detected['label_column'] == 'Hepatotoxicity'


def test_accepts_tab_separated(cfg):
    df = pd.read_csv(pd.io.common.BytesIO(_csv(200)))
    tab, rep = validate_and_prepare(df.to_csv(index=False, sep='\t').encode(), 'x.tsv', cfg)
    assert rep.ok and tab is not None


def test_rejects_missing_smiles_column(cfg):
    df = pd.DataFrame({'foo': [1, 2, 3], 'label': [0, 1, 0]})
    tab, rep = validate_and_prepare(df.to_csv(index=False).encode(), 'x.csv', cfg)
    assert not rep.ok and tab is None
    assert any('SMILES' in e for e in rep.errors)


def test_rejects_single_class(cfg):
    df = pd.DataFrame({'smiles': distinct_smiles(200), 'label': 1})
    tab, rep = validate_and_prepare(df.to_csv(index=False).encode(), 'x.csv', cfg)
    assert not rep.ok
    assert any('only one class' in e for e in rep.errors)


def test_rejects_too_small(cfg):
    tab, rep = validate_and_prepare(_csv(40), 'x.csv', cfg)
    assert not rep.ok
    assert any('below the minimum' in e for e in rep.errors)


def test_reports_unparsable_labels_and_bad_structures(cfg):
    df = pd.read_csv(pd.io.common.BytesIO(_csv(220)))
    df['label'] = df['label'].astype(object)
    df.loc[df.index[:4], 'label'] = 'maybe'
    df.loc[df.index[4:9], 'smiles'] = 'NOT_A_SMILES'
    tab, rep = validate_and_prepare(df.to_csv(index=False).encode(), 'x.csv', cfg)
    assert rep.ok
    assert rep.stats['dropped_unparsed_label'] == 4
    assert rep.stats['dropped_no_structure'] == 5


def test_reports_conflicting_labels(cfg):
    df = pd.read_csv(pd.io.common.BytesIO(_csv(220)))
    # та сама структура з протилежними мітками
    df['label'] = df['label'].astype(object)
    df.loc[df.index[0], ['smiles', 'label']] = ['CC(=O)Nc1ccc(O)cc1', 1]
    df.loc[df.index[1], ['smiles', 'label']] = ['CC(=O)Nc1ccc(O)cc1', 0]
    tab, rep = validate_and_prepare(df.to_csv(index=False).encode(), 'x.csv', cfg)
    assert rep.stats['conflicting_structures'] >= 1
    assert rep.conflicts and 'labels' in rep.conflicts[0]
    assert any('conflicting labels' in w for w in rep.warnings)


def test_standardization_canonicalizes_salt(cfg):
    df = pd.read_csv(pd.io.common.BytesIO(_csv(200)))
    df.loc[df.index[0], 'smiles'] = 'CC(=O)Nc1ccc(O)cc1.[Na+].[Cl-]'
    tab, rep = validate_and_prepare(df.to_csv(index=False).encode(), 'x.csv', cfg)
    assert rep.ok
    # протиіони вилучено, лишився найбільший ковалентний фрагмент
    assert not any('.' in s for s in tab['smiles'])


# ------------------------------------------------------------------ аудит

def _inst(n: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = np.linspace(0.05, 0.95, n)
    return pd.DataFrame({
        'cid': [f'c{i}' for i in range(n)],
        'label': rng.integers(0, 2, size=n),
        's_noisy': s,
        'ens_mean_prob': rng.random(n),
        'ens_var': rng.random(n) * 0.1,
        'local_agreement': rng.random(n),
        'loss_ens': rng.random(n),
        'mean_aum': rng.normal(size=n),
        'mean_forgetting': rng.integers(0, 4, size=n).astype(float),
    })


def test_assign_tiers_scales_with_epsilon():
    s = np.linspace(0, 1, 100)
    t = assign_tiers(s, 0.1)
    assert (t == 'high').sum() == 10
    assert (t == 'medium').sum() == 10
    # найвищі оцінки отримують найвищий пріоритет
    assert set(t[np.argsort(-s)[:10]]) == {'high'}


def test_assign_tiers_zero_epsilon():
    t = assign_tiers(np.linspace(0, 1, 50), 0.0)
    assert (t == 'high').sum() == 0


def test_build_audit_ranks_and_suggests():
    inst = _inst()
    a = build_audit(inst, distinct_smiles(len(inst)), eps_hat=0.2)
    assert a['rank'].iloc[0] == 1
    assert a['s_noisy'].is_monotonic_decreasing
    assert set(a['tier'].unique()) <= {'high', 'medium', 'low'}
    assert 'suggested_label' in a and 'label_flip' in a
    # пропозиція зміни мітки узгоджена з прогнозом ансамблю
    flip = a['ens_mean_prob'] >= 0.5
    assert (a['suggested_label'] == flip.astype(int)).all()


def test_audit_summary_counts():
    inst = _inst()
    a = build_audit(inst, distinct_smiles(len(inst)), eps_hat=0.2)
    s = audit_summary(a, 0.2)
    assert s['n_compounds'] == len(a)
    assert s['n_high'] == int((a['tier'] == 'high').sum())
    assert 0 <= s['s_mean'] <= 1


def test_top_reasons_picks_positive_contributions():
    cols = ['local_agreement', 'ens_var', 'mean_aum']
    r = top_reasons(np.array([2.0, -1.0, 0.5]), cols, top=3)
    assert len(r) == 2                      # лише додатні внески
    assert 'disagrees with the labels' in r[0]


def test_top_reasons_handles_no_signal():
    r = top_reasons(np.array([-1.0, -2.0]), ['ens_var', 'loss_ens'])
    assert len(r) == 1 and 'weak signals' in r[0]


def test_mol_svg_renders_and_highlights():
    svg = mol_svg('CC(=O)Oc1ccccc1C(=O)O')
    assert svg.startswith('<?xml') and '</svg>' in svg
    hl = mol_svg('CC(=O)Oc1ccccc1C(=O)O', highlight_smarts='c1ccccc1')
    assert len(hl) > len(svg)               # підсвічування додає елементи


def test_mol_svg_dark_palette_is_light():
    import re
    svg = mol_svg('CCO', dark=True)
    colors = set(re.findall(r'stroke:#([0-9A-Fa-f]{6})', svg))
    # вуглецевий скелет має бути світлим, інакше він невидимий на темному тлі
    assert any(int(c[:2], 16) > 0x80 for c in colors)


def test_mol_svg_invalid_returns_empty():
    assert mol_svg('NOT_A_SMILES') == ''


# ------------------------------------------------- власний набір із PubChem

def test_empirical_noise_estimate_inverts_disagreement():
    from hepatox_noise.data.sources.pubchem_assays import empirical_noise_estimate

    # за частки незгодних пар d справджується d = 2ε(1−ε)
    eps = 0.1
    d = 2 * eps * (1 - eps)
    tab = pd.DataFrame({'label': [1.0] * 10, 'disagreement': [d] * 10})
    out = empirical_noise_estimate(tab)
    assert out['implied_epsilon'] == pytest.approx(eps, abs=1e-6)


def test_empirical_noise_estimate_zero_disagreement():
    from hepatox_noise.data.sources.pubchem_assays import empirical_noise_estimate

    tab = pd.DataFrame({'label': [1.0] * 5, 'disagreement': [0.0] * 5})
    assert empirical_noise_estimate(tab)['implied_epsilon'] == pytest.approx(0.0)
