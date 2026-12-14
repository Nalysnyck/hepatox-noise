"""Кластеризація хімічного простору: алгоритм Бутіни та спільні каркаси (п. 2.3.1)."""
from __future__ import annotations

import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

from ..preprocessing.splits import murcko_scaffold


def tanimoto_distance_matrix(fps) -> list[float]:
    """Нижній трикутник матриці відстаней Танімото у форматі, якого очікує Butina."""
    dists: list[float] = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    return dists


def butina_clusters(fps, cutoff: float = 0.4) -> np.ndarray:
    """Повертає масив номерів кластерів (0..K-1), відсортованих за зменшенням розміру."""
    n = len(fps)
    if n == 0:
        return np.zeros(0, dtype=int)
    dists = tanimoto_distance_matrix(fps)
    cl = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    labels = np.full(n, -1, dtype=int)
    for k, members in enumerate(sorted(cl, key=len, reverse=True)):
        for i in members:
            labels[i] = k
    return labels


def scaffold_clusters(smiles: list[str]) -> np.ndarray:
    """Альтернативний режим: кластер = спільний молекулярний каркас."""
    keys: dict[str, int] = {}
    labels = np.zeros(len(smiles), dtype=int)
    for i, smi in enumerate(smiles):
        sc = murcko_scaffold(smi) or f'__acyclic_{i}'
        labels[i] = keys.setdefault(sc, len(keys))
    # перенумерувати за зменшенням розміру
    order = {old: new for new, (old, _) in enumerate(
        sorted(((k, int((labels == k).sum())) for k in np.unique(labels)),
               key=lambda t: t[1], reverse=True))}
    return np.array([order[v] for v in labels], dtype=int)


def coverage_by_multimember(labels: np.ndarray, min_size: int = 3) -> float:
    """Частка набору, що належить кластерам розміру не менше min_size."""
    vals, cnt = np.unique(labels, return_counts=True)
    return float(cnt[cnt >= min_size].sum() / max(len(labels), 1))


def adaptive_butina(fps, cutoffs: list[float], target_coverage: float = 0.6,
                    min_size: int = 3) -> tuple[np.ndarray, float]:
    """Кластеризація Бутіни з послабленням порога до досягнення потрібного покриття.

    Набори даних гепатотоксичності структурно дуже різнорідні: за порогом подібності
    Танімото 0,6 (відстань 0,4) переважна більшість сполук утворює одноелементні
    кластери, і покриття багатоелементними кластерами становить лише кілька відсотків.
    Тоді генератор структурованого шуму не може розмістити задану частку перевертань
    усередині кластерів і фактично деградує до симетричного шуму. Тому поріг
    послаблюється за заданим списком, поки кластери розміру >= min_size не покриють
    target_coverage набору; фактично застосований поріг фіксується в метаданих.
    """
    labels = butina_clusters(fps, cutoffs[0])
    used = cutoffs[0]
    for c in cutoffs:
        labels = butina_clusters(fps, c)
        used = c
        if coverage_by_multimember(labels, min_size) >= target_coverage:
            break
    return labels, used


def get_clusters(bundle, mode: str = 'butina', cutoff: float = 0.4,
                 cutoffs: list[float] | None = None,
                 target_coverage: float = 0.6) -> np.ndarray:
    if mode == 'scaffold':
        return scaffold_clusters(bundle.smiles)
    if mode == 'butina_adaptive':
        labels, _ = adaptive_butina(bundle.fps, cutoffs or [cutoff, 0.5, 0.6, 0.7, 0.8],
                                    target_coverage)
        return labels
    return butina_clusters(bundle.fps, cutoff)


def cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    vals, cnt = np.unique(labels, return_counts=True)
    return dict(zip(vals.tolist(), cnt.tolist()))


def configured_clusters(cfg, bundle):
    """Кластери хімічного простору за параметрами конфігурації.

    Єдина точка, через яку всі шари отримують ту саму кластеризацію: генератор
    структурованого шуму, блок ознак концентрації втрат і локалізація підозрілих
    кластерів. Так ознаки описують саме ту структуру, у якій шум вносився.
    """
    sc = cfg.noise['struct']
    return bundle.clusters(sc['cluster_mode'], float(sc['butina_cutoff']),
                           list(sc.get('cutoff_ladder', [])) or None,
                           float(sc.get('target_coverage', 0.6)))
