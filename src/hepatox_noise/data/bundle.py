"""Data Layer: завантаження стандартизованих наборів та їх представлень.

Контракт Data Layer -> Noise Injection Layer (п. 2.4.1): таблиця стандартизованих
сполук (канонічний SMILES, мітка, ідентифікатор, номер каркасної фолди) у Parquet.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from . import representations as fz
from ..preprocessing.splits import murcko_scaffold, scaffold_folds, scaffold_stats


@dataclass
class DatasetBundle:
    """Базовий набір із усіма представленнями (мітки — чисті, «як у джерелі»)."""

    name: str
    table: pd.DataFrame                 # cid, smiles, label, scaffold_fold
    ecfp: np.ndarray                    # (n, n_bits) uint8
    desc: np.ndarray                    # (n, d) float32
    desc_names: list[str]
    emb: np.ndarray                     # (n, h) ChemBERTa
    token_ids: np.ndarray               # (n, max_len) int32
    graphs: list = field(default_factory=list, repr=False)
    fps: list = field(default_factory=list, repr=False)   # ExplicitBitVect
    # Параметри пакетування графів. Були приватними ключами `_cache`, які
    # записувалися ззовні з одинадцяти місць; частина викликів задавала лише
    # `batch_size`, тож `batch_seed` там лишався нулем. Значення збережено
    # без змін — поля просто стали явними.
    batch_size: int = 50
    batch_seed: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def smiles(self) -> list[str]:
        return self.table['smiles'].tolist()

    def memo(self, key, factory):
        """Обчислює `factory()` один раз на набір і запам'ятовує під `key`.

        Потрібне моделям, які хочуть кешувати похідне представлення на час
        життя набору, не маючи доступу до його приватного кешу: саме так
        D-MPNN тримає свої пакети графів, не змушуючи шар даних знати про
        моделі (інакше `data` і `models` залежали б одне від одного).
        """
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    # ---- ліниві кеші, спільні для всіх зашумлених копій набору --------------

    @property
    def sim_matrix(self) -> np.ndarray:
        """Повна матриця подібності Танімото (n x n) на ECFP4."""
        if 'sim' not in self._cache:
            from rdkit import DataStructs
            n = len(self.fps)
            S = np.eye(n, dtype=np.float32)
            for i in range(1, n):
                s = np.asarray(DataStructs.BulkTanimotoSimilarity(self.fps[i], self.fps[:i]),
                               dtype=np.float32)
                S[i, :i] = s
                S[:i, i] = s
            self._cache['sim'] = S
        return self._cache['sim']

    @property
    def emb_std(self) -> np.ndarray:
        """Стандартизовані ембедінги трансформера (вхід класифікаційної голови)."""
        if 'emb_std' not in self._cache:
            mu, sd = self.emb.mean(0), self.emb.std(0) + 1e-6
            self._cache['emb_std'] = ((self.emb - mu) / sd).astype(np.float32)
        return self._cache['emb_std']

    @property
    def difficulty(self) -> np.ndarray:
        """Близькість сполуки до межі класів — основа шуму типу IDN.

        Обчислюється на *чистих* мітках базового набору: випадковий ліс
        навчається за каркасними фолдами, для кожної сполуки беруться прогнози
        поза її фолдою, і міра складності дорівнює 0,5 − |p̂ − 0,5| (максимум на
        самій межі, нуль для впевнено класифікованих сполук).

        Величина не залежить від конкретної зашумленої копії, тому обчислюється
        один раз на набір і кешується разом з іншими представленнями.
        """
        if 'difficulty' not in self._cache:
            from sklearn.ensemble import RandomForestClassifier

            X = np.hstack([self.ecfp.astype(np.float32), self.desc])
            y = self.y
            folds = self.folds
            p = np.full(len(y), float(y.mean()))
            for f in np.unique(folds):
                tr, te = folds != f, folds == f
                if len(np.unique(y[tr])) < 2 or not te.any():
                    continue
                m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                           max_features='sqrt', n_jobs=1,
                                           random_state=self.batch_seed)
                m.fit(X[tr], y[tr])
                p[te] = m.predict_proba(X[te])[:, 1]
            self._cache['difficulty'] = (0.5 - np.abs(p - 0.5)).astype(np.float32)
        return self._cache['difficulty']

    def clusters(self, mode: str = 'butina', cutoff: float = 0.4,
                 cutoffs: list[float] | None = None,
                 target_coverage: float = 0.6) -> np.ndarray:
        key = f'clusters_{mode}_{cutoff}'
        if key not in self._cache:
            from ..noise.clusters import get_clusters
            self._cache[key] = get_clusters(self, mode, cutoff, cutoffs, target_coverage)
        return self._cache[key]

    @property
    def y(self) -> np.ndarray:
        return self.table['label'].to_numpy(dtype=int)

    @property
    def folds(self) -> np.ndarray:
        return self.table['scaffold_fold'].to_numpy(dtype=int)

    @property
    def n(self) -> int:
        return len(self.table)


def prepared_path(paths: Paths, name: str, cfg: Cfg | None = None) -> Path:
    """Шлях до підготовленої таблиці.

    Ім'я файлу містить параметри підготовки (максимальний розмір підвибірки та
    кількість каркасних фолд), оскільки різні конфігурації експерименту дають
    різні таблиці, а каталог processed є спільним для всіх конфігурацій.
    """
    d = paths.primary / 'prepared'
    d.mkdir(parents=True, exist_ok=True)
    if cfg is None:
        return d / f'{name}.parquet'
    # Стратифікація каркасних фолд входить в імʼя файла: вона змінює склад фолд,
    # а отже й усі похідні артефакти. Без цього кеш від одного режиму тихо
    # підставлявся б іншому. Суфікса немає, коли стратифікація вимкнена, тому
    # шляхи наявного прогону лишаються незмінними.
    tag = 's' if bool(cfg.data.get('stratified_scaffold_folds', False)) else ''
    return (d / f"{name}_n{int(cfg.data['max_n'])}"
            f"_f{int(cfg.data['n_scaffold_folds'])}{tag}.parquet")


SHARD_RE = re.compile(r'^(?P<base>.+)__s(?P<idx>\d+)of(?P<total>\d+)$')


def parse_shard(name: str) -> tuple[str, int, int] | None:
    """Розбирає ім'я каркасного шарда: `tox21_srmmp__s1of3` -> ('tox21_srmmp', 1, 3)."""
    m = SHARD_RE.match(name)
    if not m:
        return None
    return m['base'], int(m['idx']), int(m['total'])


def scaffold_shards(smiles: list[str], n_shards: int, seed: int = 0) -> np.ndarray:
    """Розбиває набір на `n_shards` частин, **не розривaючи каркаси** (ADR-0004).

    Призначення шарда — не те саме, що призначення фолди. Фолди діляться
    всередині набору для навчання ансамблю; шарди ділять набір на окремі
    *базові набори*, які далі виступають незалежними групами у схемі перевірки.

    Навіщо це потрібно. Усі наявні набори гепатотоксичності перетинаються за
    сполуками на 50-97 %, тому «відкласти набір» не означає «відкласти невідому
    хімію»: ті самі сполуки лишаються в навчанні у складі іншого набору. Шарди,
    побудовані так, щоб жоден каркас Беміса-Мурко не траплявся у двох шардах,
    дають групи, незалежні **за хімією**, а не за назвою джерела.
    """
    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(smiles):
        sc = murcko_scaffold(smi)
        groups.setdefault(sc if sc else f'__acyclic_{i}', []).append(i)

    keys = list(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    shard = np.full(len(smiles), -1, dtype=int)
    sizes = np.zeros(n_shards, dtype=int)
    for k in keys:
        j = int(np.argmin(sizes))
        for i in groups[k]:
            shard[i] = j
        sizes[j] += len(groups[k])
    return shard


def prepare_table(cfg: Cfg, paths: Paths, name: str) -> pd.DataFrame:
    """Стандартизований набір -> таблиця-контракт Data Layer.

    Стратифікована підвибірка до cfg.data.max_n (п. 2.1.6, припущення 3)
    та призначення каркасних фолд.
    """
    shard = parse_shard(name)
    base = shard[0] if shard else name
    src = paths.primary / f'{base}.parquet'
    df = pd.read_parquet(src)
    df = df[df['label'].notna()].copy()
    if shard:
        _, idx, total = shard
        assign = scaffold_shards(df['smiles'].astype(str).tolist(), total,
                                 seed=int(cfg['seed']))
        df = df[assign == (idx - 1)].copy()
    df['label'] = df['label'].astype(int)
    # діагностичний набір Ambiguous не входить у навчання (п. 2.1.4)
    if 'ambiguous' in df.columns:
        df = df[~df['ambiguous'].fillna(False).astype(bool)]

    max_n = int(cfg.data['max_n'])
    if len(df) > max_n:
        rng = np.random.default_rng(cfg['seed'])
        parts = []
        for lab, grp in df.groupby('label'):
            k = max(1, int(round(max_n * len(grp) / len(df))))
            idx = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
            parts.append(grp.iloc[np.sort(idx)])
        df = pd.concat(parts).sort_index()

    df = df.reset_index(drop=True)
    out = pd.DataFrame({
        'cid': [f'{name}_{i:05d}' for i in range(len(df))],
        'name': df['name'].astype(str).values,
        'smiles': df['smiles'].astype(str).values,
        'label': df['label'].values,
    })
    # Ключ порівняння структур переноситься в підготовлену таблицю.
    # Доти його тут не було, і `compute_overlap` тихо переходив на
    # порівняння за рядком SMILES, тоді як дедуплікація в межах джерела
    # порівнює за InChIKey. Два різні ключі для того самого питання «та сама
    # це сполука чи інша» дають два різні перетини, і саме перетин є
    # підставою всіх тверджень про незалежність наборів.
    if 'inchikey' in df.columns:
        out['inchikey'] = df['inchikey'].astype(str).values
    else:
        from ..preprocessing.standardize import inchikey as _ik
        out['inchikey'] = [_ik(s) for s in out['smiles']]
    out['scaffold_fold'] = scaffold_folds(out['smiles'].tolist(),
                                          n_folds=int(cfg.data['n_scaffold_folds']),
                                          seed=int(cfg['seed']),
                                          labels=fold_labels(cfg, out['label'].to_numpy()))
    out.to_parquet(prepared_path(paths, name, cfg), index=False)
    return out


def fold_labels(cfg: Cfg, labels) -> np.ndarray | None:
    """Мітки для стратифікації каркасних фолд — або `None`, якщо її вимкнено.

    Стратифікація змінює призначення фолд, а отже і прогнози out-of-fold, а
    отже і всі вже породжені мета-приклади. Тому вона керується прапорцем
    `data.stratified_scaffold_folds`: за замовчуванням вимкнена, щоб наявний
    прогін лишався відтворюваним, а її вплив вимірюється окремою командою
    (`analysis/folds_ablation.py`), а не вмикається непомітно.
    """
    if not bool(cfg.data.get('stratified_scaffold_folds', False)):
        return None
    return np.asarray(labels)


def dataset_meta(name: str, table: pd.DataFrame) -> dict[str, float]:
    y = table['label'].to_numpy(dtype=int)
    st = scaffold_stats(table['smiles'].tolist())
    return {'dataset': name, 'n': len(table), 'pos_rate': float(y.mean()), **st}


def build_representations(cfg: Cfg, paths: Paths, name: str, table: pd.DataFrame) -> dict:
    """Обчислює та кешує ECFP4, дескриптори та ембедінги трансформера."""
    tag = f"_n{int(cfg.data['max_n'])}_b{int(cfg.data['ecfp']['n_bits'])}"
    p = fz.features_path(paths.feature, name, tag)
    smiles = table['smiles'].tolist()
    # Відповідність кешу перевіряється хешем самого переліку SMILES, а не лише
    # його довжиною: набори обрізаються до max_n, тому після зміни джерела
    # довжина може збігтися, а склад сполук — ні, і представлення тихо
    # не відповідали б таблиці.
    digest = hashlib.sha1('\n'.join(smiles).encode()).hexdigest()
    if p.exists():
        z = np.load(p, allow_pickle=True)
        cached = str(z['smiles_sha1']) if 'smiles_sha1' in z.files else None
        if cached == digest:
            return {k: z[k] for k in z.files}
        print(f'[{name}] представлення застаріли (змінився склад набору) — перераховую',
              flush=True)
    ecfp = fz.ecfp_matrix(smiles, cfg.data['ecfp']['radius'], cfg.data['ecfp']['n_bits'])
    desc = fz.descriptor_matrix(smiles, cfg.data['descriptors']['names'])
    emb = fz.chemberta_embeddings(smiles, cfg.data['chemberta']['model'],
                                  cfg.data['chemberta']['max_len'],
                                  cfg.data['chemberta']['batch_size'])
    tok = fz.smiles_token_ids(smiles, cfg.data['chemberta']['model'],
                              cfg.data['chemberta']['max_len'])
    d = {'ecfp': ecfp, 'desc': desc, 'emb': emb, 'token_ids': tok,
         'desc_names': np.array(fz.descriptor_names(cfg.data['descriptors']['names'])),
         'smiles_sha1': np.array(digest)}
    np.savez_compressed(p, **d)
    return d


def load_bundle(cfg: Cfg, paths: Paths, name: str, with_graphs: bool = True) -> DatasetBundle:
    pp = prepared_path(paths, name, cfg)
    table = pd.read_parquet(pp) if pp.exists() else prepare_table(cfg, paths, name)
    rep = build_representations(cfg, paths, name, table)
    smiles = table['smiles'].tolist()
    return DatasetBundle(
        name=name,
        table=table,
        ecfp=rep['ecfp'],
        desc=rep['desc'],
        desc_names=[str(s) for s in rep['desc_names']],
        emb=rep['emb'],
        token_ids=rep['token_ids'],
        graphs=fz.mol_graphs(smiles) if with_graphs else [],
        fps=fz.ecfp_bitvects(smiles, cfg.data['ecfp']['radius'], cfg.data['ecfp']['n_bits']),
    )


def bundle_from_frame(cfg: Cfg, name: str, table: pd.DataFrame) -> DatasetBundle:
    """Bundle для довільної таблиці (SMILES+label) — вхід користувача системи."""
    table = table.reset_index(drop=True).copy()
    if 'cid' not in table:
        table['cid'] = [f'{name}_{i:05d}' for i in range(len(table))]
    if 'scaffold_fold' not in table:
        table['scaffold_fold'] = scaffold_folds(
            table['smiles'].tolist(), int(cfg.data['n_scaffold_folds']), int(cfg['seed']),
            labels=fold_labels(cfg, table['label'].to_numpy()))
    smiles = table['smiles'].tolist()
    return DatasetBundle(
        name=name, table=table,
        ecfp=fz.ecfp_matrix(smiles, cfg.data['ecfp']['radius'], cfg.data['ecfp']['n_bits']),
        desc=fz.descriptor_matrix(smiles, cfg.data['descriptors']['names']),
        desc_names=fz.descriptor_names(cfg.data['descriptors']['names']),
        emb=fz.chemberta_embeddings(smiles, cfg.data['chemberta']['model'],
                                    cfg.data['chemberta']['max_len'],
                                    cfg.data['chemberta']['batch_size']),
        token_ids=fz.smiles_token_ids(smiles, cfg.data['chemberta']['model'],
                                      cfg.data['chemberta']['max_len']),
        graphs=fz.mol_graphs(smiles),
        fps=fz.ecfp_bitvects(smiles, cfg.data['ecfp']['radius'], cfg.data['ecfp']['n_bits']),
    )


def subset_bundle(bundle: DatasetBundle, keep: np.ndarray, cfg: Cfg,
                  name: str | None = None) -> DatasetBundle:
    """Bundle для підмножини сполук: усі представлення індексуються разом.

    Представлення перераховувати не можна й не треба — вони порядкові, тому
    правильна підмножина є звичайним зрізом за тими самими індексами. Окремо
    переноситься матриця подібності: її обчислення квадратичне за розміром
    набору, а зріз `np.ix_` дає той самий результат за мить.

    Один виклик на весь застосунок: двоетапна процедура (п. 2.3.6) і крок
    вилучення навчальних сполук ріжуть набір однаково, і розбіжність між ними
    означала б, що одна з них лишила похідний кеш від повного набору.
    """
    keep = np.asarray(keep)
    sub = DatasetBundle(
        name=name or f'{bundle.name}_subset',
        table=bundle.table.iloc[keep].reset_index(drop=True),
        ecfp=bundle.ecfp[keep], desc=bundle.desc[keep], desc_names=bundle.desc_names,
        emb=bundle.emb[keep], token_ids=bundle.token_ids[keep],
        graphs=[bundle.graphs[i] for i in keep],
        fps=[bundle.fps[i] for i in keep])
    sub._cache['sim'] = bundle.sim_matrix[np.ix_(keep, keep)]
    sub.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])
    sub.batch_seed = int(cfg['seed'])
    return sub
