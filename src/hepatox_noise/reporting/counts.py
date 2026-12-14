"""Ланцюжок підрахунків: від сирого запису до шарда.

Навіщо. У записці обсяги наборів наведені в чотирьох місцях і не сходяться:
907 у табл. 4.1 проти 1035 у табл. 4.11 для того самого DILIrank; 1784 на
рис. 3.1 проти 1680 у табл. 4.2 для клінічного корпусу; 6919 проти 6938 для
панелі апоптозу. Рецензія питає, чи це різні етапи опрацювання, і вимагає
підписати кожне число етапом.

Числа не суперечать одне одному — вони належать різним етапам, і етап ніде не
був названий. Цей модуль будує ланцюжок явно, рядок на кожен етап кожного
набору, тому питання «а це скільки й на якому етапі» має відповідь у файлі, а
не в голові автора.

Що встановлено підрахунком, а не припущенням:

* **DILIrank: 907 і 683 — різні етапи.** 907 — стандартизованих структур,
  683 — з них із бінарною міткою; решта 224 мають категорію
  «Ambiguous DILI-concern», яка не є ні позитивною, ні негативною.
* **1035 — третій етап.** Це 683 бінарних плюс 352 неоднозначні сполуки,
  долучені як контрольний сценарій. Усіх неоднозначних, унікальних за
  структурою, у DILIrank і DILIrank 2.0 разом 354; дві з них уже є серед 683,
  тому додається 352.
* **Клінічний корпус: 1784 і 1680 — різні етапи.** Шарди будуються за
  каркасами з усіх 1784 записів (595 + 595 + 594), а 104 неоднозначні
  вилучаються вже після розподілу, звідки 561 + 561 + 558 = 1680.
* **Пари «рис. 3.2 / табл. 4.1» — теж різні етапи.** Менше число в кожній
  парі — обсяг після вилучення сполук, що були в навчанні (ADR-0012), більше
  — обсяг після стандартизації.

Джерело етапів 1–6 — `03_primary/summary.csv`, який пише конвеєр приймання;
етапи 7–9 обчислюються тут із самих стандартизованих наборів.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from hepatox_noise.core import Cfg, Paths

#: Етапи ланцюжка, у порядку опрацювання. Ключ -> (назва, пояснення).
STAGES: dict[str, tuple[str, str]] = {
    'raw': ('сирих записів', 'рядків у вивантаженому джерелі'),
    'no_structure': ('без структури',
                     'запис без SMILES або структура, яку RDKit не розібрав'),
    'duplicate_rows': ('дублікатів-рядків',
                       'рядків, що після стандартизації дали наявну структуру'),
    'conflicting_structures': ('конфліктних структур',
                               'структур із суперечливими мітками в джерелі'),
    'conflicting_rows_dropped': ('вилучено через конфлікт',
                                 'рядків, вилучених разом із конфліктними структурами'),
    'consistent_duplicates_collapsed': ('злито узгоджених дублікатів',
                                        'однакова мітка — записи злито в один'),
    'final': ('стандартизованих структур',
              'унікальних структур після стандартизації й дедуплікації'),
    'binary': ('з бінарною міткою',
               'структур, яким джерело дає позитивну або негативну мітку'),
    'ambiguous': ('неоднозначних',
                  'категорія без бінарної мітки (Ambiguous DILI-concern тощо)'),
    'pos': ('позитивних', 'бінарна мітка 1'),
    'neg': ('негативних', 'бінарна мітка 0'),
}

#: Колонки `summary.csv`, які прямо є етапами ланцюжка.
FROM_SUMMARY = ('raw', 'no_structure', 'duplicate_rows', 'conflicting_structures',
                'conflicting_rows_dropped', 'consistent_duplicates_collapsed',
                'final', 'pos', 'neg')


def read_summary(paths: Paths) -> pd.DataFrame:
    p = paths.primary / 'summary.csv'
    if not p.exists():
        raise FileNotFoundError(
            'немає 03_primary/summary.csv: ланцюжок підрахунків не обчислити')
    return pd.read_csv(p)


def primary_breakdown(paths: Paths, name: str) -> dict[str, int]:
    """Розклад стандартизованого набору за міткою й неоднозначністю."""
    p = paths.primary / f'{name}.parquet'
    if not p.exists():
        return {}
    d = pd.read_parquet(p)
    out: dict[str, int] = {'final': len(d)}
    if 'label' in d.columns:
        out['binary'] = int(d['label'].notna().sum())
        out['pos'] = int((d['label'] == 1).sum())
        out['neg'] = int((d['label'] == 0).sum())
    if 'ambiguous' in d.columns:
        out['ambiguous'] = int(d['ambiguous'].fillna(False).astype(bool).sum())
    return out


def shard_sizes(cfg: Cfg, paths: Paths, base: str, n_shards: int = 3
                ) -> list[dict[str, Any]]:
    """Обсяги шардів до й після вилучення неоднозначних сполук.

    Порядок дій у `prepare_table` саме такий: шарди призначаються за
    каркасами з усіх записів із міткою, а неоднозначні вилучаються після
    розподілу. Тому сума шардів менша за обсяг набору, і різниця дорівнює
    кількості неоднозначних — це й розходження 1784 проти 1680.
    """
    from ..data.bundle import prepared_path, scaffold_shards

    p = paths.primary / f'{base}.parquet'
    if not p.exists():
        return []
    d = pd.read_parquet(p)
    d = d[d['label'].notna()]
    assign = scaffold_shards(d['smiles'].astype(str).tolist(), n_shards,
                             seed=int(cfg['seed']))
    amb = (d['ambiguous'].fillna(False).astype(bool).to_numpy()
           if 'ambiguous' in d.columns else None)

    rows: list[dict[str, Any]] = []
    for j in range(n_shards):
        name = f'{base}__s{j + 1}of{n_shards}'
        усього = int((assign == j).sum())
        неодн = int(((assign == j) & amb).sum()) if amb is not None else 0
        готовий = prepared_path(paths, name, cfg)
        rows.append({
            'набір': name,
            'шард_за_каркасами': усього,
            'неоднозначних_у_шарді': неодн,
            'у_навчанні': усього - неодн,
            'підготовлено_на_диску': (len(pd.read_parquet(готовий))
                                      if готовий.exists() else None),
        })
    return rows


def ambiguous_control_size(cfg: Cfg, paths: Paths, base: str = 'dilirank'
                           ) -> dict[str, Any]:
    """Обсяг контрольного набору «базовий + неоднозначні».

    Відповідає на 1035 = 683 + 352 у табл. 4.11. Неоднозначні беруться з
    DILIrank і DILIrank 2.0 разом, унікалізуються за структурою, і з них
    вилучаються ті, що вже є в базовому наборі.
    """
    from ..analysis.external import ambiguous_compounds
    from ..data.bundle import prepared_path

    pp = prepared_path(paths, base, cfg)
    if not pp.exists():
        return {}
    table = pd.read_parquet(pp)
    amb = ambiguous_compounds(paths)
    поза = amb[~amb['smiles'].isin(set(table['smiles']))]
    за_джерелом = amb['source'].value_counts().to_dict() if len(amb) else {}
    return {
        'базовий_набір': base,
        'базових_сполук': len(table),
        'неоднозначних_унікальних': len(amb),
        'з_них_уже_в_базі': len(amb) - len(поза),
        'долучено': len(поза),
        'контрольний_набір': len(table) + len(поза),
        'за_джерелом': за_джерелом,
    }


# ------------------------------------------------------------------- побудова

COLUMNS = ('набір', 'етап', 'порядок', 'значення', 'пояснення')


def iter_rows(cfg: Cfg, paths: Paths) -> Iterator[dict[str, Any]]:
    """Рядки ланцюжка: по одному на кожен етап кожного набору."""
    summary = read_summary(paths)
    for _, r in summary.iterrows():
        name = str(r['dataset'])
        extra = primary_breakdown(paths, name)
        for order, key in enumerate(FROM_SUMMARY, start=1):
            if key not in r.index:
                continue
            yield {'набір': name, 'етап': STAGES[key][0], 'порядок': order,
                   'значення': int(r[key]), 'пояснення': STAGES[key][1]}
        # Бінарна підвибірка й неоднозначні: їх у summary.csv немає, а саме
        # на них тримається розходження 907/683.
        for order, key in ((7.5, 'binary'), (7.6, 'ambiguous')):
            if key in extra:
                yield {'набір': name, 'етап': STAGES[key][0], 'порядок': order,
                       'значення': extra[key], 'пояснення': STAGES[key][1]}


def write(cfg: Cfg, paths: Paths) -> Path:
    """Пише `07_reporting/counts_chain.csv`."""
    rows = sorted(iter_rows(cfg, paths), key=lambda r: (r['набір'], r['порядок']))
    out = paths.reporting / 'counts_chain.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerows(rows)
    return out


def write_shards(cfg: Cfg, paths: Paths, bases: tuple[str, ...] = ('clinical',)
                 ) -> Path:
    """Пише `07_reporting/counts_shards.csv`: обсяги шардів і втрата на них."""
    rows: list[dict[str, Any]] = []
    for base in bases:
        rows.extend(shard_sizes(cfg, paths, base))
    out = paths.reporting / 'counts_shards.csv'
    if rows:
        pd.DataFrame(rows).to_csv(out, index=False)
    return out


def chain_for(paths: Paths, name: str) -> dict[str, int]:
    """Ланцюжок одного набору як словник етап -> значення (для прози)."""
    df = pd.read_csv(paths.reporting / 'counts_chain.csv')
    q = df[df['набір'] == name]
    return {str(r['етап']): int(r['значення']) for _, r in q.iterrows()}
