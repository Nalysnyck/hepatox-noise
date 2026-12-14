"""Вплив стратифікації каркасних фолд за міткою (закриває п. 4 наукового аудиту).

Каркасне розбиття (п. 2.2.4) гарантує, що структурні аналоги не розходяться між
навчанням і перевіркою, але нічого не гарантує щодо балансу класів. На наборах
із сильним дисбалансом (hepatox_pc: близько 10 % позитивних) окрема фолда може
містити надто мало позитивного класу, і тоді поведінкові ознаки з неї
відображають брак класу, а не реакцію ансамблю на шум.

Аудит зафіксував це як напрям доробки, а не як закриту проблему, бо наявний код
лише **обходить** вироджені фолди (пропускає ті, де в навчальній частині один
клас, і заповнює прогноз базовою частотою). Модуль дає стратифікованій схемі
кількісну оцінку й відповідає на два окремі питання:

1. **Чи є проблема взагалі** — наскільи нерівномірно розподілений позитивний
   клас за фолдами без стратифікації (вимірюється прямо на складі фолд, без
   жодного навчання);
2. **Чи змінює стратифікація результат** — чи відрізняються за двома схемами
   якість базових моделей і, що важливіше для діагностики, здатність траєкторії
   навчання відокремлювати справді перевернуті мітки.

Друге питання вимагає навчання ансамблю, тому обчислюється на обмеженій сітці
копій одного набору: повний прогін обох схем означав би подвоєння найдовшого
етапу конвеєра.
"""
from __future__ import annotations

import copy as _copy

import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from ..preprocessing.splits import scaffold_folds
from ..training.ensemble import run_ensemble
from ..noise.inject import NoisySpec, make_noisy

SCHEMES = ('plain', 'stratified')


def _cfg_for(cfg: Cfg, scheme: str) -> Cfg:
    c = _copy.deepcopy(cfg)
    # через індексацію: `Cfg.__getattr__` повертає нову обгортку (див. meta/tuning.py)
    c['data']['stratified_scaffold_folds'] = (scheme == 'stratified')
    return c


# --------------------------------------------------- 1) склад фолд, без навчання


def fold_composition(cfg: Cfg, paths: Paths, datasets: list[str]) -> pd.DataFrame:
    """Склад фолд за двома схемами: розміри та кількість позитивних прикладів.

    Обчислюється на вже підготовлених таблицях, тому не вимагає ні навчання, ні
    повторної стандартизації.
    """
    from ..data.bundle import prepared_path

    n_folds = int(cfg.data['n_scaffold_folds'])
    rows: list[dict] = []
    for name in datasets:
        p = prepared_path(paths, name, _cfg_for(cfg, 'plain'))
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        smiles = df['smiles'].astype(str).tolist()
        y = df['label'].to_numpy(dtype=int)

        for scheme in SCHEMES:
            labels = y if scheme == 'stratified' else None
            folds = scaffold_folds(smiles, n_folds=n_folds, seed=int(cfg['seed']),
                                   labels=labels)
            sizes, poss = [], []
            for f in range(n_folds):
                m = folds == f
                sizes.append(int(m.sum()))
                poss.append(int(y[m].sum()))
            sizes_a, poss_a = np.array(sizes), np.array(poss)
            rates = poss_a / np.maximum(sizes_a, 1)
            # вироджена фолда: у навчальній частині (решта фолд) один клас, або
            # сама фолда не містить жодного позитивного прикладу
            degenerate = 0
            for f in range(n_folds):
                m = folds == f
                if poss_a[f] == 0 or len(np.unique(y[~m])) < 2:
                    degenerate += 1
            rows.append({
                'dataset': name, 'scheme': scheme, 'n': int(len(y)),
                'pos_rate_overall': float(y.mean()),
                'min_fold_pos': int(poss_a.min()), 'max_fold_pos': int(poss_a.max()),
                'min_fold_pos_rate': float(rates.min()),
                'max_fold_pos_rate': float(rates.max()),
                'pos_rate_spread': float(rates.max() - rates.min()),
                'pos_rate_std': float(rates.std()),
                'size_spread': int(sizes_a.max() - sizes_a.min()),
                'degenerate_folds': degenerate,
            })
    return pd.DataFrame(rows)


def composition_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Зведення за схемами: наскільки рівніше розподілено класи."""
    if df.empty:
        return pd.DataFrame()
    return (df.groupby('scheme')
            .agg(n_datasets=('dataset', 'nunique'),
                 pos_rate_spread=('pos_rate_spread', 'mean'),
                 pos_rate_std=('pos_rate_std', 'mean'),
                 min_fold_pos=('min_fold_pos', 'min'),
                 size_spread=('size_spread', 'mean'),
                 degenerate_folds=('degenerate_folds', 'sum'))
            .reset_index())


# ------------------------------------------- 2) вплив на поведінку ансамблю


def run_ablation(cfg: Cfg, paths: Paths, dataset: str, levels: list[float],
                 types: list[str], models: list[str] | None = None,
                 repeats: int = 1, verbose: bool = True) -> pd.DataFrame:
    """Сітка «тип × рівень» за двома схемами фолд -> таблиця порівняння."""
    from sklearn.metrics import roc_auc_score

    from ..data.bundle import load_bundle
    from ..core.metrics import classification_metrics
    from .chemberta_ablation import _suspicion_scores

    models = models or ['rf', 'xgb', 'dmpnn']
    rows: list[dict] = []
    for scheme in SCHEMES:
        c = _cfg_for(cfg, scheme)
        bundle = load_bundle(c, paths, dataset)
        bundle.batch_size = int(c.ensemble['dmpnn']['batch_size'])
        bundle.batch_seed = int(c['seed'])

        clusters = None
        if 'STRUCT' in types:
            clusters = bundle.clusters(c.noise['struct']['cluster_mode'],
                                       float(c.noise['struct']['butina_cutoff']),
                                       list(c.noise['struct'].get('cutoff_ladder', [])) or None,
                                       float(c.noise['struct'].get('target_coverage', 0.6)))

        for t in types:
            for eps in levels:
                for r in range(repeats):
                    spec = NoisySpec(dataset=dataset, noise_type=t, eps_nominal=eps,
                                     repeat=r, seed=int(c['seed']) + r)
                    noisy = make_noisy(bundle, spec, clusters, dict(c['noise']))
                    run = run_ensemble(c, bundle, noisy.y_obs, uid=f'folds_{scheme}',
                                       models=models, seed=int(c['seed']))
                    mask = noisy.mask
                    for mname, o in run.outputs.items():
                        m = classification_metrics(noisy.y_obs, o.oof_prob, prefix='')
                        auroc_noise = float('nan')
                        s = _suspicion_scores(o, noisy.y_obs)
                        if s is not None and mask.any() and not mask.all():
                            auroc_noise = float(roc_auc_score(mask.astype(int), s))
                        rows.append({
                            'scheme': scheme, 'dataset': dataset, 'model': mname,
                            'noise_type': t, 'eps_nominal': float(eps),
                            'eps_actual': float(noisy.eps_actual), 'repeat': r,
                            'auroc_obs': float(m.get('auroc', float('nan'))),
                            'bacc_obs': float(m.get('bacc', float('nan'))),
                            'auroc_noise_detection': auroc_noise})
                    if verbose:
                        print(f'[{scheme}] {t} ε={noisy.eps_actual:.3f} r{r}: готово',
                              flush=True)
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame) -> pd.DataFrame:
    """Парне порівняння схем на тих самих копіях (критерій Вілкоксона)."""
    if df.empty or df['scheme'].nunique() < 2:
        return pd.DataFrame()
    from scipy.stats import wilcoxon

    key = ['dataset', 'model', 'noise_type', 'eps_nominal', 'repeat']
    rows = []
    for metric in ('auroc_obs', 'bacc_obs', 'auroc_noise_detection'):
        wide = df.pivot_table(index=key, columns='scheme', values=metric)
        if not {'plain', 'stratified'} <= set(wide.columns):
            continue
        a = wide['stratified'].to_numpy(dtype=float)
        b = wide['plain'].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        p = float('nan')
        if len(a) >= 3 and not np.allclose(a, b):
            p = float(wilcoxon(a, b).pvalue)
        rows.append({'metric': metric, 'n_pairs': int(len(a)),
                     'stratified': float(np.mean(a)) if len(a) else float('nan'),
                     'plain': float(np.mean(b)) if len(b) else float('nan'),
                     'delta': float(np.mean(a - b)) if len(a) else float('nan'),
                     'p_wilcoxon': p})
    return pd.DataFrame(rows)
