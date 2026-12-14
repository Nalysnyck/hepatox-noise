"""Алгоритм виявлення підозрілих хімічних кластерів (п. 2.3.5).

(1) кластеризація Бутіни з тим самим порогом, що в генераторі шуму;
(2) середня ймовірність зашумленості кластера s̄m;
(3) перестановочний тест значущості + поправка Бенʼяміні-Хохберга;
(4) для значущих кластерів — максимальна спільна підструктура та перетин із PAINS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

RDLogger.DisableLog('rdApp.*')

_PAINS_CATALOG: FilterCatalog | None = None


def pains_catalog() -> FilterCatalog:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog(params)
    return _PAINS_CATALOG


def pains_hits(smiles: list[str]) -> list[str]:
    """Назви сповіщень PAINS [8], що спрацювали для сполук кластера."""
    cat = pains_catalog()
    names: list[str] = []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for e in cat.GetMatches(m):
            names.append(e.GetDescription())
    return names


def permutation_test(s: np.ndarray, clusters: np.ndarray, n_perm: int = 10000,
                     seed: int = 0, min_size: int = 3) -> pd.DataFrame:
    """Емпіричне p-значення перевищення s̄m над загальним середнім.

    Мітки кластерної приналежності перемішуються n_perm разів; для кожного кластера
    обчислюється частка перестановок, у яких середнє не менше за спостережуване.
    """
    rng = np.random.default_rng(seed)
    s = np.asarray(s, dtype=float)
    labels, sizes = np.unique(clusters, return_counts=True)
    keep = labels[sizes >= min_size]
    if len(keep) == 0:
        return pd.DataFrame(columns=['cluster', 'size', 's_mean', 'p_value'])

    n_lab = int(labels.max()) + 1
    cnts = np.bincount(clusters, minlength=n_lab)
    sums_obs = np.bincount(clusters, weights=s, minlength=n_lab)
    obs = np.divide(sums_obs, np.maximum(cnts, 1))[keep]
    counts = np.zeros(len(keep), dtype=np.int64)
    # перестановка значень s рівносильна перестановці кластерних міток
    for _ in range(n_perm):
        perm = rng.permutation(s)
        means = np.divide(np.bincount(clusters, weights=perm, minlength=n_lab),
                          np.maximum(cnts, 1))
        counts += means[keep] >= obs
    rows = [{'cluster': int(c), 'size': int(cnts[c]), 's_mean': float(obs[i]),
             'p_value': float((counts[i] + 1) / (n_perm + 1))} for i, c in enumerate(keep)]
    return pd.DataFrame(rows).sort_values('p_value').reset_index(drop=True)


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Поправка на множинні порівняння за процедурою Бенʼяміні-Хохберга."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out_adj = np.empty(n)
    out_adj[order] = adj
    return out_adj <= q, out_adj


def common_substructure(smiles: list[str], timeout: int = 10) -> str:
    """Максимальна спільна підструктура (MCS) засобами RDKit [10]."""
    mols = [m for m in (Chem.MolFromSmiles(s) for s in smiles) if m is not None]
    if len(mols) < 2:
        return ''
    try:
        res = rdFMCS.FindMCS(mols, timeout=timeout, completeRingsOnly=True,
                             ringMatchesRingOnly=True)
        return res.smartsString if res and not res.canceled else ''
    except Exception:
        return ''


def suspicious_clusters(smiles: list[str], s: np.ndarray, clusters: np.ndarray,
                        n_perm: int = 10000, q: float = 0.05, seed: int = 0,
                        min_size: int = 3, max_report: int = 25) -> pd.DataFrame:
    """Перелік підозрілих кластерів із мотивом, розміром та локальним рівнем шуму.

    Саме ця таблиця є формою, придатною для передавання куратору бази даних
    на повторний експертний перегляд (п. 2.3.5).
    """
    tab = permutation_test(s, clusters, n_perm=n_perm, seed=seed, min_size=min_size)
    if tab.empty:
        return tab
    sig, adj = benjamini_hochberg(tab['p_value'].to_numpy(), q)
    tab['p_adj'] = adj
    tab['significant'] = sig
    tab['global_s_mean'] = float(np.mean(s))
    tab['enrichment'] = tab['s_mean'] / max(float(np.mean(s)), 1e-9)

    motifs, pains, members = [], [], []
    for _, r in tab.iterrows():
        idx = np.where(clusters == int(r['cluster']))[0]
        smis = [smiles[i] for i in idx]
        members.append(';'.join(smis[:10]))
        if r['significant'] and len(motifs) < max_report:
            motifs.append(common_substructure(smis))
            hits = pains_hits(smis)
            vals, cnt = np.unique(hits, return_counts=True) if hits else (np.array([]), np.array([]))
            pains.append(f'{vals[int(np.argmax(cnt))]} ({int(cnt.max())}/{len(smis)})'
                         if len(vals) else '')
        else:
            motifs.append('')
            pains.append('')
    tab['mcs_smarts'] = motifs
    tab['pains_alert'] = pains
    tab['members'] = members
    return tab.sort_values(['significant', 's_mean'], ascending=[False, False]).reset_index(drop=True)
