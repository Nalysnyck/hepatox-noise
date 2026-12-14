"""Наскрізна валідація системи з відомою ґрунт-правдою на реальних даних.

Схема leave-one-dataset-out (п. 2.2.4) оцінює метамодель на мета-прикладах,
але не перевіряє *повний* шлях застосування системи до реального набору: етап 1
за ненормованими ознаками, двоетапне оцінювання базового профілю (п. 2.3.6) та
нормування (2.1) відносно *оціненого*, а не відомого еталона.

Цей модуль закриває цю прогалину: у реальний набір додатково вноситься шум
відомого рівня та типу, після чого запускається звичайна процедура діагностики.
Якщо система коректна, оцінка ε̂ має відповідати сумі власного (невідомого)
рівня шуму набору та внесеної добавки, а відхилення показує систематичне
зміщення процедури.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from ..data.bundle import DatasetBundle, load_bundle
from ..inference.diagnose import diagnose_dataset
from ..noise.inject import NoisySpec, make_noisy


def spiked_bundle(cfg: Cfg, bundle: DatasetBundle, noise_type: str, eps: float,
                  seed: int) -> tuple[DatasetBundle, np.ndarray, float]:
    """Копія набору з додатково внесеним шумом відомого рівня."""
    clusters = None
    if noise_type == 'STRUCT':
        clusters = bundle.clusters(cfg.noise['struct']['cluster_mode'],
                                   float(cfg.noise['struct']['butina_cutoff']),
                                   list(cfg.noise['struct'].get('cutoff_ladder', [])) or None,
                                   float(cfg.noise['struct'].get('target_coverage', 0.6)))
    spec = NoisySpec(dataset=bundle.name, noise_type=noise_type, eps_nominal=eps,
                     repeat=0, seed=seed)
    copy_ = make_noisy(bundle, spec, clusters, dict(cfg['noise']))

    table = bundle.table.copy()
    table['label'] = copy_.y_obs
    sub = DatasetBundle(name=f'{bundle.name}_spike_{noise_type}_{eps:.2f}', table=table,
                        ecfp=bundle.ecfp, desc=bundle.desc, desc_names=bundle.desc_names,
                        emb=bundle.emb, token_ids=bundle.token_ids,
                        graphs=bundle.graphs, fps=bundle.fps)
    sub._cache['sim'] = bundle.sim_matrix
    sub.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])
    sub.batch_seed = int(cfg['seed'])
    return sub, copy_.mask, copy_.eps_actual


def expected_epsilon(eps_base: float, eps_spike: float) -> float:
    """Очікуваний сумарний рівень шуму після внесення добавки.

    Внесений шум перевертає мітки незалежно від того, чи були вони вже хибними,
    тому частки не додаються, а комбінуються: приклад лишається хибно розміченим,
    якщо він був хибним і не перевернутий, або був правильним і перевернутий.
    """
    return eps_base * (1.0 - eps_spike) + (1.0 - eps_base) * eps_spike


def run_spike_study(cfg: Cfg, paths: Paths, dataset: str, meta_bundle: dict,
                    instance_model, levels: list[float], types: list[str],
                    eps_base: float | None = None, verbose: bool = True) -> pd.DataFrame:
    """Сітка «тип × рівень» внесеного шуму -> таблиця порівняння оцінки з ґрунт-правдою."""
    bundle = load_bundle(cfg, paths, dataset)
    bundle.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])

    rows: list[dict] = []
    if eps_base is None:
        res0 = diagnose_dataset(cfg, bundle, meta_bundle, instance_model, verbose=False)
        eps_base = float(res0['prediction']['eps_hat'])
        rows.append({'dataset': dataset, 'noise_type': 'NONE', 'eps_spike': 0.0,
                     'eps_expected': eps_base, 'eps_hat': eps_base,
                     'eps_lo': res0['prediction']['eps_lo'],
                     'eps_hi': res0['prediction']['eps_hi'],
                     'type_pred': res0['prediction']['type_pred'],
                     'converged': bool(res0['converged']), 'error': 0.0,
                     'expected_in_ci': True, 'instance_auroc': float('nan')})
        if verbose:
            print(f'[{dataset}] власний рівень шуму ε̂₀ = {eps_base:.4f}', flush=True)

    from sklearn.metrics import roc_auc_score

    for t in types:
        for eps in levels:
            sub, mask, eps_actual = spiked_bundle(cfg, bundle, t, eps, int(cfg['seed']) + 7)
            res = diagnose_dataset(cfg, sub, meta_bundle, instance_model, verbose=False)
            p = res['prediction']
            exp = expected_epsilon(eps_base, eps_actual)
            # чи знаходить система саме ті мітки, які були перевернуті
            auroc = float('nan')
            if mask.any() and not mask.all():
                auroc = float(roc_auc_score(mask.astype(int),
                                            res['instance']['s_noisy'].to_numpy()))
            row = {'dataset': dataset, 'noise_type': t, 'eps_spike': float(eps_actual),
                   'eps_expected': exp, 'eps_hat': p['eps_hat'], 'eps_lo': p['eps_lo'],
                   'eps_hi': p['eps_hi'], 'type_pred': p['type_pred'],
                   'p_type_correct': float(p['type_proba'].get(t, 0.0)),
                   'converged': bool(res['converged']),
                   'error': p['eps_hat'] - exp,
                   'expected_in_ci': bool(p['eps_lo'] <= exp <= p['eps_hi']),
                   'instance_auroc': auroc}
            rows.append(row)
            if verbose:
                print(f'[{dataset}] {t} +{eps_actual:.3f}: ε̂={p["eps_hat"]:.4f} '
                      f'(очікувано {exp:.4f}, похибка {row["error"]:+.4f}), '
                      f'тип={p["type_pred"]}, AUROC(s)={auroc:.3f}', flush=True)
    return pd.DataFrame(rows)
