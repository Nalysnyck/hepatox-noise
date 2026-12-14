"""Перетин набору з тими даними, на яких навчено метамодель.

Навіщо це окремо. Оцінка має сенс лише для набору, якого модель не бачила.
Назва набору про це не свідчить: клінічний корпус `clinical` зведено з
`dilirank`, `dilist`, `dilirank2` і `liew` (ADR-0006), тому діагностика
будь-якого з цих чотирьох є діагностикою навчальних даних, хоч у переліку
базових наборів їх і немає. Так само панелі `panel_*` і `hepatox_pc2`
походять із тієї самої бібліотеки скринінгу, що й `tox21_srmmp` та
`hepatox_pc`.

Виміряно: перетин кожного набору шару 03_primary із навчальними джерелами
становить 79-100 %. Жоден еталонний набір не є відкладеним. Це не
припущення і не оцінка — це підрахунок за канонічними ключами InChI, і саме
тому він робиться тут, а не описується словами в інтерфейсі.

Наслідок для користувача: єдине чесне вимірювання похибки дає перевірка за
схемою «виключити один набір», де набір відкладають на рівні мета-прикладів,
а рівень шуму внесено навмисно й тому відомий.
"""
from __future__ import annotations

import json

import pandas as pd

from ..core import Cfg, Paths

#: Назва файлу з кешем. Перетин змінюється лише разом із шаром 03_primary.
CACHE = 'training_overlap.json'


def training_roots(cfg: Cfg) -> list[str]:
    """Корені назв наборів, з яких породжено мета-приклади.

    У профілі перелічено каркасні шарди (`clinical__s1of3`), а в шарі
    03_primary лежить джерело цілком (`clinical`), тому порівнюється корінь.
    """
    return sorted({str(d).split('__')[0] for d in cfg['data']['base_datasets']})


def _keys(paths: Paths, name: str) -> set[str] | None:
    p = paths.primary / f'{name}.parquet'
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=['inchikey'])
    return set(df['inchikey'].dropna().astype(str))


def compute(cfg: Cfg, paths: Paths) -> dict[str, dict]:
    """Частка сполук кожного набору, присутніх у навчальних джерелах."""
    roots = training_roots(cfg)
    train: set[str] = set()
    for r in roots:
        k = _keys(paths, r)
        if k:
            train |= k

    out: dict[str, dict] = {}
    for p in sorted(paths.primary.glob('*.parquet')):
        k = _keys(paths, p.stem)
        if not k:
            continue
        shared = len(k & train)
        out[p.stem] = {
            'n': len(k),
            'n_in_training': shared,
            'fraction': round(shared / len(k), 4) if k else 0.0,
            'is_training_source': p.stem in roots,
        }
    return {'training_roots': roots, 'n_training_compounds': len(train),
            'datasets': out}


def load(cfg: Cfg, paths: Paths, recompute: bool = False) -> dict[str, dict]:
    """Перетин із кешем у шарі 02_interim."""
    p = paths.interim / CACHE
    if p.exists() and not recompute:
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            pass        # пошкоджений кеш не привід відмовити: перерахуємо
    res = compute(cfg, paths)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    return res


def fraction_for(overlap: dict, name: str) -> float | None:
    """Частка для одного набору; `None`, якщо набір не вимірювався."""
    rec = (overlap.get('datasets') or {}).get(name)
    return None if rec is None else float(rec['fraction'])


# ------------------------------------------- вилучення навчальних сполук

def training_keys(cfg: Cfg, paths: Paths) -> set[str]:
    """Канонічні ключі InChI усіх сполук, на яких навчено метамодель.

    Множина будується з джерел, а не з каркасних шардів: шард є підмножиною
    свого джерела, і всі шарди разом дають те саме. Якщо файла джерела немає,
    воно просто не додається — це робить множину меншою, тобто вилучення
    обережнішим, і ніколи не викидає зайвого.
    """
    out: set[str] = set()
    for root in training_roots(cfg):
        k = _keys(paths, root)
        if k:
            out |= k
    return out


def table_keys(table: pd.DataFrame) -> pd.Series:
    """Ключі InChI рядків таблиці; за потреби рахуються зі SMILES.

    Набір користувача приходить без колонки `inchikey`, а порівнювати треба
    структуру, не рядок SMILES: та сама сполука записується десятком різних
    SMILES, і порівняння за текстом пропустило б майже всі збіги.
    """
    if 'inchikey' in table.columns:
        s = table['inchikey'].astype(str)
        if (s.str.len() > 0).all():
            return s
    from ..preprocessing.standardize import inchikey

    return table['smiles'].astype(str).map(inchikey)


def not_in_training(table: pd.DataFrame, train: set[str]) -> pd.Series:
    """Маска рядків, яких немає в навчальних даних.

    Сполука без обчислюваного ключа (RDKit не розібрав структуру) лишається:
    її не доведено навчальною, а мовчазне вилучення нерозібраних структур
    зменшувало б набір із причини, не пов'язаної з перетином.
    """
    keys = table_keys(table)
    return ~keys.isin(train) | (keys.astype(str).str.len() == 0)
