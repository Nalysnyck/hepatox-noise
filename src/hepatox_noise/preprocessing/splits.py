"""Розбиття за каркасами Беміса-Мурко (п. 2.2.4)."""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Загальний каркас Беміса-Мурко; порожній рядок для ациклічних сполук."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=include_chirality)
    except Exception:
        return ''


def scaffold_folds(smiles: list[str], n_folds: int = 5, seed: int = 0,
                   labels: np.ndarray | None = None) -> np.ndarray:
    """Повертає номер фолди для кожної сполуки.

    Сполуки зі спільним каркасом потрапляють в одну фолду. Групи розподіляються
    жадібно за зменшенням розміру у найменш заповнену фолду (balanced scaffold split).
    Ациклічні сполуки (порожній каркас) трактуються як окремі одноелементні групи,
    щоб не утворювати одну велику штучну групу.

    `labels` — необов'язкова **стратифікація за міткою** (закриває п. 4 наукового
    аудиту). Без неї фолда розподіляється лише за розміром, і при сильному
    дисбалансі класів (hepatox_pc: 10 % позитивних) окрема фолда може майже не
    містити позитивного класу: модель на ній або не навчається зовсім, або дає
    вироджений прогноз, і поведінкові ознаки з такої фолди відображають не
    реакцію на шум, а брак класу. Зі `labels` група розміщується у фолду, яка
    найменше відхиляє від балансу **одночасно** за розміром і за кількістю
    позитивних прикладів — це стандартна жадібна стратифікована каркасна схема.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(smiles):
        sc = murcko_scaffold(smi)
        key = sc if sc else f'__acyclic_{i}'
        groups.setdefault(key, []).append(i)

    keys = list(groups)
    rng.shuffle(keys)
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    folds = np.full(len(smiles), -1, dtype=int)
    sizes = np.zeros(n_folds, dtype=int)

    if labels is None:
        for k in keys:
            f = int(np.argmin(sizes))
            for i in groups[k]:
                folds[i] = f
            sizes[f] += len(groups[k])
        return folds

    y = np.asarray(labels).astype(int)
    pos = np.zeros(n_folds, dtype=int)
    n_total = len(smiles)
    # Скільки прикладів і скільки позитивних має містити ідеально збалансована
    # фолда. Заповненість фолди за кожним критерієм нормується на свою квоту,
    # тому обидві величини безрозмірні й дорівнюють 1 для точно заповненої фолди.
    quota_size = max(n_total / n_folds, 1.0)
    quota_pos = max(float(y.sum()) / n_folds, 1.0)

    # Правило «за найгіршим критерієм»: група йде у фолду, де **максимальна** з
    # двох заповненостей після вставки буде найменшою. Це усталене правило
    # ітеративної стратифікації, і воно обране не за аналогією, а за
    # вимірюванням на десяти базових наборах (`analysis/folds_ablation.py`):
    # середній розкид частки позитивних за фолдами 0,011 проти 0,070 без
    # стратифікації, за того самого балансу розмірів. Правила «сума
    # заповненостей» (0,097) і «сума квадратів відхилень» (0,354) виявилися
    # гіршими за відсутність стратифікації взагалі, бо обидва дозволяють
    # покращити один критерій за рахунок провалу другого.
    for k in keys:
        idx = groups[k]
        g_size = len(idx)
        g_pos = int(y[idx].sum())
        best_f, best_cost = 0, None
        for f in range(n_folds):
            cost = max((sizes[f] + g_size) / quota_size,
                       (pos[f] + g_pos) / quota_pos)
            if best_cost is None or cost < best_cost:
                best_f, best_cost = f, cost
        for i in idx:
            folds[i] = best_f
        sizes[best_f] += g_size
        pos[best_f] += g_pos
    return folds


def scaffold_stats(smiles: list[str]) -> dict[str, float]:
    scs = [murcko_scaffold(s) for s in smiles]
    non_empty = [s for s in scs if s]
    return {
        'n_scaffolds': float(len(set(non_empty))),
        'acyclic_fraction': float(sum(1 for s in scs if not s) / max(len(scs), 1)),
        'scaffold_diversity': float(len(set(non_empty)) / max(len(non_empty), 1)),
    }
