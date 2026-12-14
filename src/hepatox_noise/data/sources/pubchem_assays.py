"""Побудова власного набору даних гепатотоксичності з PubChem BioAssay.

Мотивація. Усі наявні набори (DILIrank, DILIst, Liew, LiverTox) мають *експертні*
мітки, тому їхній істинний рівень шуму принципово неспостережуваний. Натомість
набір, зібраний із кількох **незалежних інструментальних** аналізів на клітинах
печінки, дає додаткову перевагу: для кожної сполуки відома кількість аналізів, у
яких вона була активною, а отже — пряма емпірична міра неузгодженості розмітки
(міжаналізна розбіжність). Це робить такий набір природним полігоном для перевірки
оцінок ε̂: систему можна порівняти з величиною, обчисленою незалежно від неї.

Схема побудови:
  1) для кожного обраного аналізу (AID) вивантажується таблиця активностей;
  2) сполуки зводяться за CID, для кожної рахується n_tested та n_active;
  3) мітка призначається консенсусом: позитивна, якщо частка активних аналізів
     перевищує порог; сполуки з проміжною часткою позначаються як неоднозначні;
  4) структури беруться зі SMILES, що постачаються разом з активностями
     (за потреби доповнюються через PUG REST за CID).

Обрані аналізи (усі — на клітинах печінки людини, різні механізми та платформи):
  * LTEA_HepaRG_LDH_cytotoxicity      — вихід ЛДГ, лінія HepaRG (пошкодження мембран)
  * APR_HepG2_CellLoss_24hr / _72hr   — втрата клітин, HepG2 (Apredica, два терміни)
  * ATG_XTT_Cytotoxicity              — XTT-цитотоксичність, HepG2 (Attagene)
  * TOX21_RT_HEPG2_FLO_40hr_viability — життєздатність HepG2 (CellTox Green)
  * TOX21_MMP_ratio                   — мітохондріальний мембранний потенціал
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PUG = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug'
EUTILS = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'

# AID -> коротка назва; механізм наведено в описі модуля
LIVER_ASSAYS: dict[int, str] = {
    2283563: 'HepaRG_LDH',
    2282908: 'HepG2_CellLoss_24h',
    2282915: 'HepG2_CellLoss_72h',
    2283584: 'HepG2_XTT',
    2283888: 'HepG2_CellTox_40h',
    2283792: 'MMP_ratio',
}


@dataclass
class FetchStats:
    aid: int
    name: str
    rows: int
    active: int
    inactive: int
    inconclusive: int


def _request(url: str, retries: int = 4, timeout: int = 90) -> bytes | None:
    """Запит до PubChem із повторами та дотриманням обмежень на частоту."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'hepatox-noise/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def search_assays(term: str, retmax: int = 40) -> list[int]:
    """Пошук аналізів за ключовим словом (E-utilities, база pcassay)."""
    url = (f'{EUTILS}/esearch.fcgi?db=pcassay&term={urllib.parse.quote(term)}'
           f'&retmax={retmax}&retmode=json')
    raw = _request(url)
    if not raw:
        return []
    return [int(x) for x in json.loads(raw)['esearchresult']['idlist']]


def assay_summary(aids: list[int]) -> pd.DataFrame:
    """Зведення за аналізами: кількість сполук, активних, неактивних."""
    rows = []
    for i in range(0, len(aids), 20):
        chunk = ','.join(str(a) for a in aids[i:i + 20])
        raw = _request(f'{PUG}/assay/aid/{chunk}/summary/JSON')
        if not raw:
            continue
        for s in json.loads(raw).get('AssaySummaries', {}).get('AssaySummary', []):
            rows.append({'aid': s.get('AID'), 'name': (s.get('Name') or '')[:160],
                         'n_cid': s.get('CIDCountAll', 0),
                         'n_active': s.get('CIDCountActive', 0),
                         'n_inactive': s.get('CIDCountInactive', 0)})
        time.sleep(0.3)
    return pd.DataFrame(rows)


def _fetch_assay_concise(aid: int) -> pd.DataFrame | None:
    """Резервний шлях для великих аналізів.

    Повна таблиця (`/CSV`) обмежена 10 000 записами і для найбільших аналізів
    повертає PUGREST.BadRequest «Too many SIDs». Скорочене подання
    (`/concise/JSON`) такого обмеження не має, але не містить SMILES — їх
    доводиться доповнювати окремо за CID.
    """
    raw = _request(f'{PUG}/assay/aid/{aid}/concise/JSON', timeout=300)
    if not raw:
        return None
    tab = json.loads(raw).get('Table', {})
    cols = tab.get('Columns', {}).get('Column', [])
    rows = [r.get('Cell', []) for r in tab.get('Row', [])]
    if not cols or not rows:
        return None
    df = pd.DataFrame(rows, columns=cols)
    ren = {'CID': 'PUBCHEM_CID', 'Activity Outcome': 'PUBCHEM_ACTIVITY_OUTCOME'}
    return df.rename(columns={k: v for k, v in ren.items() if k in df.columns})


def fetch_assay(aid: int, cache_dir: Path) -> pd.DataFrame | None:
    """Таблиця активностей одного аналізу (CID, outcome, SMILES), з кешуванням на диск."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f'aid_{aid}.csv'
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    raw = _request(f'{PUG}/assay/aid/{aid}/CSV', timeout=300)
    df = None
    if raw and not raw.lstrip().startswith(b'Status:'):
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        except Exception:
            df = None
    if df is None or 'PUBCHEM_ACTIVITY_OUTCOME' not in df.columns:
        df = _fetch_assay_concise(aid)
    if df is None:
        return None
    df.to_csv(p, index=False)
    time.sleep(0.5)
    return df


def _normalize(df: pd.DataFrame, aid: int, name: str) -> tuple[pd.DataFrame, FetchStats]:
    cols = {c.upper(): c for c in df.columns}
    cid_c = cols.get('PUBCHEM_CID')
    out_c = cols.get('PUBCHEM_ACTIVITY_OUTCOME')
    smi_c = cols.get('PUBCHEM_EXT_DATASOURCE_SMILES')
    if cid_c is None or out_c is None:
        return pd.DataFrame(), FetchStats(aid, name, 0, 0, 0, 0)
    d = df[[c for c in (cid_c, out_c, smi_c) if c is not None]].copy()
    d.columns = ['cid', 'outcome'] + (['smiles'] if smi_c else [])
    d = d[pd.to_numeric(d['cid'], errors='coerce').notna()]
    d['cid'] = d['cid'].astype(float).astype(int)
    d['outcome'] = d['outcome'].astype(str).str.strip()
    d = d[d['outcome'].isin(['Active', 'Inactive', 'Inconclusive'])]
    st = FetchStats(aid, name, len(d), int((d['outcome'] == 'Active').sum()),
                    int((d['outcome'] == 'Inactive').sum()),
                    int((d['outcome'] == 'Inconclusive').sum()))
    # неоднозначні результати не беруть участі в консенсусі
    d = d[d['outcome'].isin(['Active', 'Inactive'])]
    d['active'] = (d['outcome'] == 'Active').astype(int)
    d['assay'] = name
    if 'smiles' not in d.columns:
        d['smiles'] = np.nan
    # одна сполука може мати кілька записів у межах аналізу — беремо максимум
    d = (d.groupby('cid')
         .agg(active=('active', 'max'), smiles=('smiles', 'first'))
         .reset_index().assign(assay=name))
    return d, st


def fetch_cid_smiles(cids: list[int], cache: Path, chunk: int = 150) -> dict[int, str]:
    """Канонічні SMILES за CID через PUG REST (із кешем у JSON)."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    known: dict[str, str] = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [c for c in cids if str(c) not in known]
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        raw = _request(f'{PUG}/compound/cid/{",".join(map(str, part))}/property/SMILES/JSON')
        if raw:
            for p in json.loads(raw).get('PropertyTable', {}).get('Properties', []):
                smi = p.get('SMILES') or p.get('CanonicalSMILES') or p.get('IsomericSMILES')
                if smi:
                    known[str(p['CID'])] = smi
        cache.write_text(json.dumps(known))
        time.sleep(0.3)
    return {int(k): v for k, v in known.items()}


def build_dataset(paths, assays: dict[int, str] | None = None,
                  min_assays: int = 2, pos_threshold: float = 0.5,
                  ambiguous_band: tuple[float, float] = (0.34, 0.66),
                  verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Збирає власний набір; повертає (таблиця сполук, зведення за аналізами).

    `min_assays`     — мінімальна кількість аналізів, у яких сполука перевірена;
    `pos_threshold`  — частка активних аналізів, вище якої мітка позитивна;
    `ambiguous_band` — смуга часток, у якій сполука позначається неоднозначною
                       (вона не отримує бінарної мітки, але лишається в таблиці
                       як діагностичний піднабір, за аналогією з Ambiguous у DILIrank).
    """
    assays = assays or LIVER_ASSAYS
    cache = Path(paths.raw) / 'pubchem_assays'
    frames, stats = [], []
    for aid, name in assays.items():
        df = fetch_assay(aid, cache)
        if df is None:
            if verbose:
                print(f'[pubchem] AID {aid} ({name}): не вдалося завантажити', flush=True)
            continue
        norm, st = _normalize(df, aid, name)
        stats.append(st)
        if len(norm):
            frames.append(norm)
        if verbose:
            print(f'[pubchem] AID {aid} ({name}): {st.rows} записів, '
                  f'{st.active} активних, {st.inactive} неактивних, '
                  f'{st.inconclusive} неоднозначних', flush=True)
    if not frames:
        raise RuntimeError('no assay was downloaded')

    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(index='cid', columns='assay', values='active', aggfunc='max')
    agg = pd.DataFrame({
        'n_tested': wide.notna().sum(axis=1),
        'n_active': wide.sum(axis=1, min_count=1).fillna(0),
    })
    agg['active_fraction'] = agg['n_active'] / agg['n_tested'].clip(lower=1)
    agg = agg[agg['n_tested'] >= min_assays]

    smi = (long.dropna(subset=['smiles']).groupby('cid')['smiles'].first())
    table = agg.join(smi, how='left')
    missing = table.index[table['smiles'].isna()].tolist()
    if missing:
        if verbose:
            print(f'[pubchem] доповнюю SMILES для {len(missing)} сполук за CID…', flush=True)
        extra = fetch_cid_smiles(missing, Path(paths.interim) / 'pubchem_cid_smiles.json')
        table.loc[table['smiles'].isna(), 'smiles'] = [extra.get(c) for c in missing]
    table = table[table['smiles'].notna()].reset_index()

    lo, hi = ambiguous_band
    table['ambiguous'] = (table['active_fraction'] > lo) & (table['active_fraction'] < hi)
    table['label'] = np.where(table['ambiguous'], np.nan,
                              (table['active_fraction'] >= pos_threshold).astype(float))
    # міжаналізна розбіжність: частка пар аналізів із різним вердиктом
    f = table['active_fraction']
    table['disagreement'] = 2 * f * (1 - f) * table['n_tested'] / (table['n_tested'] - 1).clip(lower=1)
    table['name'] = 'CID' + table['cid'].astype(str)
    table['label_raw'] = table['active_fraction'].round(3)

    out = table[['cid', 'name', 'smiles', 'label', 'label_raw', 'ambiguous',
                 'n_tested', 'n_active', 'active_fraction', 'disagreement']]
    return out, pd.DataFrame([s.__dict__ for s in stats])


def empirical_noise_estimate(table: pd.DataFrame) -> dict[str, float]:
    """Емпірична оцінка рівня шуму за міжаналізною розбіжністю.

    Для сполуки, перевіреної в k аналізах, частка незгодних пар оцінює 2ε(1 − ε),
    якщо кожен аналіз помиляється з імовірністю ε незалежно. Усереднення за
    набором і розв'язання цього рівняння дає оцінку ε, повністю незалежну від
    розробленої системи.
    """
    d = table.loc[table['label'].notna(), 'disagreement'].mean()
    eps = float((1.0 - np.sqrt(max(1.0 - 2.0 * float(d), 0.0))) / 2.0)
    return {'mean_pairwise_disagreement': float(d), 'implied_epsilon': eps}
