"""Схеми перевірки узагальнення метамоделі на нові набори (ADR-0004).

Базова схема leave-one-dataset-out припускає, що базові набори незалежні. Для
наборів гепатотоксичності це припущення **хибне**: виміряний перетин за
структурою становить

    dilirank ~ dilirank2   878 сполук (96,7 % меншого набору)
    dilirank ~ dilist      802 (88,3 %)
    dilirank ~ liew        735 (80,9 %)
    tox21_srmmp ~ hepatox_pc  3773 (68,8 %)

Залишаючи dilirank2 поза навчанням, ми лишаємо в навчанні практично ті самі
сполуки у складі dilirank. Оцінка узагальнення «на новий набір» тоді вимірює не
те, що заявлено, і зміщена оптимістично.

Модуль дає три схеми:

* `lodo`     — вихідна; лишається для порівняння і для показу величини зміщення;
* `losfo`    — leave-one-source-family-out: цілою групою відкладається родина
               джерел (клінічні проти інструментальних). Груп лише дві, тому
               схема груба, зате гарантовано без перетину за походженням;
* `lodo_oe`  — **основна**: leave-one-dataset-out з виключенням перетину. При
               відкладенні набору D з навчальної частини вилучаються всі набори,
               чий перетин із D перевищує `max_overlap`. Схема зберігає стільки
               ж розбиттів, скільки наборів, але жодне з них не має суттєвого
               перетину між навчанням і тестом.

Чому перетин не можна прибрати на рівні сполук. Мета-приклад — це вектор ознак
*усього набору*, обчислений на всіх його сполуках. Прибрати з уже обчисленого
мета-прикладу вплив окремих сполук неможливо, тому виключення робиться на рівні
цілих наборів.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Родини джерел. Клінічні набори походять від експертної оцінки випадків у людей
# (FDA LTKB та літературна вибірка Liew); інструментальні — від автоматизованих
# аналізів на клітинних лініях печінки.
SOURCE_FAMILIES: dict[str, str] = {
    # зведений клінічний корпус (ADR-0006): чотири клінічні джерела перетинаються
    # на 66-99 %, тому вони зводяться в один корпус і діляться на каркасні шарди
    'clinical': 'clinical',
    'dilirank': 'clinical',
    'dilirank2': 'clinical',
    'dilist': 'clinical',
    'liew': 'clinical',
    'livertox': 'clinical',
    'tox21_srmmp': 'invitro',
    'hepatox_pc': 'invitro',
    'hepatox_pc2': 'invitro',
}

#: Схеми перевірки, від найслабшої до найсуворішої за рівнем незалежності
#: відкладеного набору. Різниця між ними — єдине, що відрізняє твердження
#: «працює на нових копіях» від твердження «працює на новій хімії», тому її
#: описано тут, а не лишено на здогад за назвою.
#:
#: `lodo` — відкладається один базовий набір, решта йде в навчання як є.
#:   Відкладений набір може мати спільні сполуки з навчальними, тому оцінка
#:   відповідає узагальненню на новий **набір**, а не на нову хімію.
#: `losfo` — відкладається ціла родина джерел (клінічні, Tox21, HepatoxPC).
#:   Найсуворіша за походженням даних, але дає лише стільки розбиттів,
#:   скільки є родин, тобто три, і фактично дві з непорожнім навчанням.
#: `lodo_oe` — як `lodo`, але з навчання додатково вилучаються набори, що
#:   перетинаються з відкладеним понад `max_overlap` (типово 25 %). Поріг
#:   відсікає сильні перетини, але **не** зводить їх до нуля: набір із
#:   перетином 24 % лишається в навчанні.
#: `lodo_zero` — як `lodo_oe` з порогом нуль: вилучається кожен набір, що має
#:   з відкладеним хоча б одну спільну стандартизовану структуру. Це єдина
#:   схема, за якої твердження про узагальнення на нову хімію перевіряється,
#:   а не припускається (ADR-0016).
SCHEMES = ('lodo', 'losfo', 'lodo_oe', 'lodo_zero')

#: Поріг перетину за схемами. Для `lodo_zero` він нульовий, тобто вилучається
#: будь-який непорожній перетин.
SCHEME_MAX_OVERLAP = {'lodo_oe': 0.25, 'lodo_zero': 0.0}


def family_of(dataset: str) -> str:
    """Родина джерела набору; каркасний шард успадковує родину базового набору."""
    base = dataset.split('__s')[0]
    if base in SOURCE_FAMILIES:
        return SOURCE_FAMILIES[base]
    if base.startswith('panel_'):
        return 'invitro'
    return 'other'


# ----------------------------------------------------------------- перетин наборів

def compute_overlap(paths, datasets: list[str], cfg=None) -> pd.DataFrame:
    """Матриця перетину наборів за структурою (частка меншого набору).

    Перетин вимірюється на **підготовлених** таблицях, тобто саме на тих
    сполуках, на яких породжено мета-приклади: набори обрізаються до `max_n`, і
    перетин повних джерел відрізнявся б від фактичного. Для каркасних шардів
    власного файла в шарі 03_primary немає, тому підготовлена таблиця — єдине
    правильне джерело.
    """
    from ..data.bundle import prepared_path

    sets: dict[str, set] = {}
    for d in datasets:
        df = None
        if cfg is not None:
            p = prepared_path(paths, d, cfg)
            if p.exists():
                df = pd.read_parquet(p)
        if df is None:
            p = Path(paths.primary) / f'{d}.parquet'
            if not p.exists():
                continue
            df = pd.read_parquet(p)
        # Один ключ, і він обчислюється, якщо його немає. Доти тут був
        # тихий перехід на рядок SMILES: підготовлені таблиці стовпця
        # `inchikey` не мали, тому перетин між наборами вимірювався за
        # SMILES, а дедуплікація в межах джерела — за InChIKey. Питання те
        # саме — «та сама це сполука чи інша», — і відповідь мусить бути
        # одна, інакше перетин залежить від того, звідки прийшла таблиця.
        if 'inchikey' in df.columns:
            keys = df['inchikey'].astype(str)
        else:
            from ..preprocessing.standardize import inchikey as _ik
            keys = df['smiles'].astype(str).map(_ik)
        sets[d] = {k for k in keys.dropna().astype(str) if k}

    names = sorted(sets)
    M = pd.DataFrame(0.0, index=names, columns=names)
    for a in names:
        for b in names:
            if a == b:
                M.loc[a, b] = 1.0
                continue
            inter = len(sets[a] & sets[b])
            M.loc[a, b] = inter / max(min(len(sets[a]), len(sets[b])), 1)
    return M


def load_overlap(paths, datasets: list[str] | None = None,
                 recompute: bool = False, cfg=None) -> pd.DataFrame:
    """Матриця перетину з кешем у шарі 02_interim."""
    p = Path(paths.interim) / 'overlap_matrix.csv'
    if p.exists() and not recompute:
        M = pd.read_csv(p, index_col=0)
        if datasets is None or set(datasets) <= set(M.index):
            return M
    M = compute_overlap(paths, datasets or list(SOURCE_FAMILIES), cfg=cfg)
    M.to_csv(p)
    return M


# ------------------------------------------------------------------------- розбиття

def splits(meta: pd.DataFrame, scheme: str = 'lodo_oe',
           overlap: pd.DataFrame | None = None,
           max_overlap: float = 0.25) -> list[dict]:
    """Перелік розбиттів: [{'name', 'test_mask', 'train_mask', 'excluded'}, ...]."""
    if scheme not in SCHEMES:
        raise ValueError(f'unknown scheme {scheme}; available: {SCHEMES}')
    ds = meta['dataset'].to_numpy()
    out: list[dict] = []

    if scheme == 'losfo':
        fam = np.array([family_of(d) for d in ds])
        for f in sorted(set(fam)):
            te = fam == f
            if te.sum() == 0 or (~te).sum() == 0:
                continue
            out.append({'name': f, 'test_mask': te, 'train_mask': ~te, 'excluded': []})
        return out

    for held in sorted(set(ds)):
        te = ds == held
        if scheme == 'lodo':
            out.append({'name': held, 'test_mask': te, 'train_mask': ~te, 'excluded': []})
            continue

        # lodo_oe і lodo_zero: прибираємо з навчання набори, що перетинаються
        # з відкладеним понад поріг. Для lodo_zero поріг нульовий, тому
        # порівняння строге: вилучається будь-який непорожній перетин.
        thr = SCHEME_MAX_OVERLAP.get(scheme, max_overlap) \
            if scheme == 'lodo_zero' else max_overlap
        excluded = []
        if overlap is not None and held in overlap.index:
            for other in sorted(set(ds)):
                if other == held:
                    continue
                if other not in overlap.columns:
                    continue
                v = float(overlap.loc[held, other])
                if (v > thr) if thr > 0 else (v > 0):
                    excluded.append(other)
        tr = ~te & ~np.isin(ds, excluded)
        if tr.sum() == 0:
            continue
        # Фактичний максимальний перетин, що лишився в навчанні, — величина,
        # яку й потрібно звіряти з твердженнями про нову хімію. Доти вона
        # ніде не фіксувалася, тому «понад 25 % вилучено» читалося як
        # «перетину немає».
        left_ds = [o for o in sorted(set(ds))
                   if o != held and o not in excluded]
        left = 0.0
        src = ''
        if overlap is not None and held in overlap.index:
            vals = {o: float(overlap.loc[held, o]) for o in left_ds
                    if o in overlap.columns}
            if vals:
                src = max(vals, key=vals.get)
                left = vals[src]
        out.append({'name': held, 'test_mask': te, 'train_mask': tr,
                    'excluded': excluded, 'max_overlap_left': left,
                    'overlap_source': src})
    return out


def describe(sp: list[dict], meta: pd.DataFrame) -> pd.DataFrame:
    """Склад розбиттів — таблиця для звіту та фронтенду."""
    rows = []
    for s in sp:
        tr_ds = sorted(set(meta.loc[s['train_mask'], 'dataset']))
        rows.append({'split': s['name'], 'n_train': int(s['train_mask'].sum()),
                     'n_test': int(s['test_mask'].sum()),
                     'n_train_datasets': len(tr_ds),
                     'train_datasets': ', '.join(tr_ds),
                     'excluded_for_overlap': ', '.join(s['excluded']),
                     'max_overlap_left': s.get('max_overlap_left'),
                     'overlap_source': s.get('overlap_source', '')})
    return pd.DataFrame(rows)


# --------------------------------------------------- довірчі інтервали за наборами

def grouped_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 0,
                         statistic=np.mean) -> tuple[float, float, float]:
    """Довірчий інтервал статистики з ресемплінгом **наборів**, а не рядків.

    Мета-приклади того самого набору сильно залежні (спільні сполуки, спільний
    еталонний профіль z₀), тому звичайний бутстреп за рядками дає надто вузький
    інтервал. Ресемплінг на рівні наборів відповідає тому, як узагальнення
    справді перевіряється: на новий набір, а не на новий рядок.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    uniq = np.unique(groups)
    if len(uniq) < 2 or len(values) == 0:
        v = float(statistic(values)) if len(values) else float('nan')
        return v, float('nan'), float('nan')

    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    by_group = {g: values[groups == g] for g in uniq}
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        stats[b] = statistic(np.concatenate([by_group[g] for g in pick]))
    return (float(statistic(values)),
            float(np.percentile(stats, 100 * alpha / 2)),
            float(np.percentile(stats, 100 * (1 - alpha / 2))))


def conditional_coverage(preds: pd.DataFrame, by: str = 'eps_bin',
                         n_bins: int = 5) -> pd.DataFrame:
    """Покриття інтервалу окремо за рівнем шуму та за набором.

    Маргінальне покриття може бути номінальним і при тому, що інтервал
    систематично не покриває малі рівні шуму й надто широкий для великих.
    Умовне покриття виявляє таку компенсацію.
    """
    df = preds.dropna(subset=['eps_lo', 'eps_hi', 'eps_true']).copy()
    if df.empty:
        return pd.DataFrame()
    df['covered'] = (df['eps_true'] >= df['eps_lo']) & (df['eps_true'] <= df['eps_hi'])
    df['width'] = df['eps_hi'] - df['eps_lo']
    if by == 'eps_bin':
        df['grp'] = pd.cut(df['eps_true'], bins=n_bins)
    else:
        df['grp'] = df[by]
    g = (df.groupby('grp', observed=True)
         .agg(n=('covered', 'size'), picp=('covered', 'mean'),
              mean_width=('width', 'mean'), mae=('eps_true', 'size'))
         .reset_index())
    g['mae'] = (df.groupby('grp', observed=True)
                .apply(lambda t: float(np.mean(np.abs(t['eps_true'] - t['eps_hat']))),
                       include_groups=False).to_numpy())
    g['grp'] = g['grp'].astype(str)
    return g
