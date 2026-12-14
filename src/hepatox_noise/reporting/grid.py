"""Реєстр сітки експериментів: що саме породжено, а не що мало бути.

Навіщо. У записці сказано, що мета-вибірка складається з 684 зашумлених
копій і 9 чистих. Рецензія зауважує, що повна сітка без повторів дає
9 × 4 × 12 = 432, а рівність 684 = 9 × 4 × 19 допускає різні розкладки
повторень, і вимагає подати фактичні рівні, повторення, зерна, частки й
зміни балансу класів.

Підрахунок показує, що жодна з двох арифметик не описує стану справ. Повна
сітка — 9 наборів × 4 механізми × 12 рівнів × 3 повторення = 1296 копій, і
породжено з них 684, тобто 52,8 %. Розподіл за парами «набір × механізм»
нерівномірний (від 15 до 25 копій), бо порядок обходу сітки перемішується
навмисно (щоб перерваний прогін давав збалансоване покриття), а прогін
справді був перерваний. Називати 684 «сіткою» означало б приховати, що це
**підвибірка** сітки, і саме це приховування рецензія і намагається
розкрити.

Реєстр друкує фактичний стан: скільки є з кожної комірки, яких бракує, які
зерна використано, наскільки фактичний рівень шуму відрізняється від
заданого і як змінився баланс класів.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hepatox_noise.core import Cfg, Paths

#: Службові стовпці мета-таблиці, що описують породження копії.
SPEC_COLS = ('uid', 'dataset', 'noise_type', 'eps_nominal', 'eps_actual',
             'repeat', 'seed', 'kappa', 'n', 'delta_pos_rate',
             'struct_n_clusters_chosen', 'struct_f_in', 'struct_p_out',
             'struct_in_cluster_flip_share')


def meta_path(paths: Paths) -> Path:
    return paths.model_input / 'meta_all.parquet'


def load_specs(paths: Paths) -> pd.DataFrame:
    """Метадані породження всіх мета-прикладів."""
    p = meta_path(paths)
    if not p.exists():
        raise FileNotFoundError('немає meta_all.parquet: сітку не описати')
    d = pd.read_parquet(p)
    cols = [c for c in SPEC_COLS if c in d.columns]
    return d[cols].copy()


def planned(cfg: Cfg) -> dict[str, Any]:
    """Повна сітка за конфігурацією — те, що мало бути породжено."""
    n = cfg.get('noise', {})
    levels = list(n.get('levels', []))
    types = list(n.get('types', []))
    repeats = int(n.get('repeats', 1))
    datasets = list(cfg.data.get('base_datasets', []))
    return {
        'наборів': len(datasets),
        'механізмів': len(types),
        'рівнів': len(levels),
        'повторень': repeats,
        'копій_у_повній_сітці': len(datasets) * len(types) * len(levels) * repeats,
        'рівні': levels,
        'механізми': types,
        'набори': datasets,
    }


def coverage(cfg: Cfg, paths: Paths) -> dict[str, Any]:
    """Фактичне покриття сітки проти запланованого."""
    d = load_specs(paths)
    noisy = d[d['noise_type'] != 'CLEAN']
    clean = d[d['noise_type'] == 'CLEAN']
    pl = planned(cfg)

    комірки = noisy.groupby(['dataset', 'noise_type', 'eps_nominal']).size()
    повних = int((комірки >= pl['повторень']).sum())
    всіх_комірок = pl['наборів'] * pl['механізмів'] * pl['рівнів']
    пара = noisy.groupby(['dataset', 'noise_type']).size()

    return {
        'зашумлених_копій': len(noisy),
        'чистих_копій': len(clean),
        'усього_мета_прикладів': len(d),
        'копій_у_повній_сітці': pl['копій_у_повній_сітці'],
        'частка_сітки': round(len(noisy) / pl['копій_у_повній_сітці'], 4),
        'комірок_сітки': всіх_комірок,
        'комірок_із_копіями': int(len(комірки)),
        'комірок_із_повним_числом_повторень': повних,
        'копій_на_пару_мін': int(пара.min()),
        'копій_на_пару_макс': int(пара.max()),
        'рівнів_фактично': int(noisy['eps_nominal'].round(3).nunique()),
        'повторень_фактично': sorted(int(x) for x in noisy['repeat'].unique()),
        'зерен_унікальних': int(noisy['seed'].nunique()) if 'seed' in noisy else 0,
    }


def fidelity(paths: Paths) -> dict[str, Any]:
    """Точність відтворення заданого рівня — із явно названими агрегаціями.

    У §4.2.3 стоять два числа, 0,0002 і 0,0010, і текст не каже, що вони
    агрегують. Перше — максимум відхилення фактичного рівня від заданого,
    друге — максимум **розкиду між механізмами** за того самого заданого
    рівня. Це різні величини, і друга є тією, що справді потрібна: вона
    обмежує, наскільки порівняння механізмів може бути зміщене через
    неоднаковий фактичний рівень.
    """
    d = load_specs(paths)
    noisy = d[d['noise_type'] != 'CLEAN']
    dev = (noisy['eps_actual'] - noisy['eps_nominal']).abs()

    # Розкид між механізмами, два групування — і вони дають різні числа,
    # тому обидва названо.
    #
    # У межах набору розкид тотожно нульовий, і це не випадковість: усі
    # чотири механізми перевертають рівно m = round(eps*n) міток того самого
    # набору, тому фактичний рівень у них збігається до останнього знака.
    # Саме це й потрібне для порівняння механізмів, і твердження виходить
    # сильнішим за наведене в записці.
    g_in = noisy.groupby(['dataset', 'eps_nominal'])['eps_actual']
    spread_in = g_in.max() - g_in.min()
    # Якщо ж набори об'єднати, розкид з'являється — але він походить не від
    # механізму, а від того, що m округлюється до цілого при різних n.
    g_pool = noisy.groupby('eps_nominal')['eps_actual']
    spread_pool = g_pool.max() - g_pool.min()
    return {
        'відхилення_макс': float(dev.max()),
        'відхилення_середнє': float(dev.mean()),
        'відхилення_медіана': float(dev.median()),
        'розкид_у_межах_набору_макс': float(spread_in.max()),
        'розкид_у_межах_набору_середній': float(spread_in.mean()),
        'розкид_між_наборами_макс': float(spread_pool.max()),
        'розкид_між_наборами_середній': float(spread_pool.mean()),
        'копій': int(len(noisy)),
        'груп_у_межах_набору': int(len(spread_in)),
    }


def class_balance_shift(paths: Paths) -> pd.DataFrame:
    """Зміна частки позитивного класу за механізмами й рівнями.

    Вимога п. 2.3.1 — нерозрізненність механізмів за тривіальними
    статистиками. Зсув балансу класів є однією з них, і за побудовою він
    різний для симетричного та спрямованого шуму. Тому таблиця показує його
    прямо, а не лишає читачеві здогадуватися, наскільки «тривіальні
    статистики» справді тривіальні.
    """
    d = load_specs(paths)
    noisy = d[d['noise_type'] != 'CLEAN']
    if 'delta_pos_rate' not in noisy.columns:
        return pd.DataFrame()
    return noisy.groupby('noise_type')['delta_pos_rate'].agg(
        копій='size', середнє='mean', медіана='median',
        мін='min', макс='max', скв='std')


def write(cfg: Cfg, paths: Paths) -> tuple[Path, Path]:
    """Пише реєстр сітки та зведення покриття."""
    specs = load_specs(paths)
    out1 = paths.reporting / 'grid_registry.csv'
    specs.sort_values(['dataset', 'noise_type', 'eps_nominal', 'repeat']) \
         .to_csv(out1, index=False)

    cov = coverage(cfg, paths)
    fid = fidelity(paths)
    rows = [{'показник': k, 'значення': v} for k, v in
            {**cov, **fid}.items()]
    out2 = paths.reporting / 'grid_coverage.csv'
    pd.DataFrame(rows).to_csv(out2, index=False)
    return out1, out2


def missing_cells(cfg: Cfg, paths: Paths) -> pd.DataFrame:
    """Комірки сітки, у яких копій менше за заплановане число повторень."""
    d = load_specs(paths)
    noisy = d[d['noise_type'] != 'CLEAN']
    pl = planned(cfg)
    є = noisy.groupby(['dataset', 'noise_type', 'eps_nominal']).size()
    rows = []
    for ds in pl['набори']:
        for t in pl['механізми']:
            for lv in pl['рівні']:
                n = int(є.get((ds, t, round(float(lv), 10)), 0))
                if n == 0:
                    # Рівні в таблиці можуть мати іншу точність запису.
                    поблизу = [v for (a, b, c), v in є.items()
                               if a == ds and b == t and abs(c - lv) < 1e-6]
                    n = int(поблизу[0]) if поблизу else 0
                if n < pl['повторень']:
                    rows.append({'набір': ds, 'механізм': t, 'рівень': lv,
                                 'є': n, 'заплановано': pl['повторень']})
    return pd.DataFrame(rows)
