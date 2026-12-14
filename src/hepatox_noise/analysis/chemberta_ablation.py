"""Порівняння двох режимів SMILES-трансформера: донавчання проти замороженого кодувальника.

Проєкт (п. 2.2.1) передбачає трансформер, що донавчається на цільовій задачі.
Реалізація за замовчуванням використовує заморожений кодувальник із легкою
класифікаційною головою, бо повне донавчання на кожній зашумленій копії сітки
«набір x тип x рівень x повторення» на CPU недосяжне за часом.

Цей модуль перетворює це відхилення з **припущення** на **виміряний факт**:
обидва режими прогоняються на тій самій сітці копій одного набору, після чого
порівнюються не лише якість базової моделі, а й те, що з неї постає для
діагностики — поведінкові ознаки третього блоку (п. 2.3.2).

Ключовий показник — не AUROC самої моделі. Для діагностики шуму важлива не
точність базової моделі, а **характер її реакції на шум** (п. 2.2.1), тому
головним критерієм є те, наскільки добре траєкторія навчання відокремлює
справді перевернуті мітки: AUROC виявлення маски зашумленості за ознаками
рівня прикладу, що обчислюються з траєкторії. Якщо цей показник у двох режимах
збігається, заморожений кодувальник не позбавляє систему діагностичного
сигналу, і вибір режиму є питанням обчислювальної вартості, а не коректності.
"""
from __future__ import annotations

import copy as _copy
import time

import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from ..data.bundle import load_bundle
from ..training.ensemble import run_ensemble
from ..noise.inject import NoisySpec, make_noisy

MODES = ('frozen', 'finetune')


def _cfg_for_mode(cfg: Cfg, mode: str) -> Cfg:
    """Копія конфігурації з увімкненим або вимкненим донавчанням."""
    c = _copy.deepcopy(cfg)
    # Через індексацію, а не через атрибут: `Cfg.__getattr__` повертає нову
    # обгортку над вкладеним словником, і запис у неї не доходить до конфігурації.
    block = dict(c['ensemble'].get('chemberta', {}) or {})
    block['finetune'] = (mode == 'finetune')
    c['ensemble']['chemberta'] = block
    return c


def _aum(traj: np.ndarray, train_mask: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Площа під відступом (AUM) [14] щодо **призначеної** мітки.

    Відступ приклада на епосі — різниця між упевненістю моделі в призначеному
    класі та в протилежному: для бінарної задачі це 2·conf − 1, де conf дорівнює
    p при мітці 1 і 1 − p при мітці 0. Усереднення йде за епохами та за тими
    фолдами, де приклад був у **навчальній** частині: саме там модель мала
    можливість запам'ятати хибну мітку, і саме там відступ її викриває.

    Помилково розмічені приклади мають систематично нижчий AUM.
    """
    # traj: (n_folds, n_epochs, n); train_mask: (n_folds, n)
    n = traj.shape[2]
    out = np.zeros(n)
    cnt = np.zeros(n)
    y = np.asarray(y).astype(bool)
    for f in range(traj.shape[0]):
        p = traj[f].astype(np.float64)                      # (n_epochs, n)
        conf = np.where(y[None, :], p, 1.0 - p)             # упевненість у призначеній мітці
        margin = 2.0 * conf - 1.0
        in_train = train_mask[f]
        out[in_train] += margin[:, in_train].mean(axis=0)
        cnt[in_train] += 1
    return np.divide(out, np.maximum(cnt, 1))


def _suspicion_scores(outputs, y: np.ndarray) -> np.ndarray | None:
    """Підозрілість мітки з траєкторії навчання (п. 2.3.2, блок 3): −AUM."""
    traj, tmask = outputs.traj, outputs.train_mask
    if traj is None or tmask is None:
        return None
    return -np.asarray(_aum(traj, tmask, y), dtype=float)


def run_ablation(cfg: Cfg, paths: Paths, dataset: str, levels: list[float],
                 types: list[str], repeats: int = 1,
                 verbose: bool = True) -> pd.DataFrame:
    """Сітка «тип × рівень» у двох режимах -> таблиця порівняння.

    Прогоняється **лише** модель `chemberta`: решта ансамблю від режиму не
    залежить, і її повторне навчання лише збільшило б час без впливу на
    порівняння.
    """
    from sklearn.metrics import roc_auc_score

    from ..core.metrics import classification_metrics

    rows: list[dict] = []
    for mode in MODES:
        c = _cfg_for_mode(cfg, mode)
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

                    t0 = time.time()
                    run = run_ensemble(c, bundle, noisy.y_obs, uid=f'ablation_{mode}',
                                       models=['chemberta'], seed=int(c['seed']))
                    elapsed = time.time() - t0

                    o = run.outputs['chemberta']
                    m = classification_metrics(noisy.y_obs, o.oof_prob, prefix='')
                    # розрив train/val — ознака запам'ятовування (п. 2.3.2, блок 1)
                    gap = float(np.nanmean(o.train_prob_mean - o.oof_prob))

                    # головний показник: чи відокремлює траєкторія справді хибні мітки
                    s = _suspicion_scores(o, noisy.y_obs)
                    mask = noisy.mask
                    auroc_noise = float('nan')
                    if s is not None and mask.any() and not mask.all():
                        auroc_noise = float(roc_auc_score(mask.astype(int), s))

                    rows.append({'mode': mode, 'dataset': dataset, 'noise_type': t,
                                 'eps_nominal': float(eps),
                                 'eps_actual': float(noisy.eps_actual), 'repeat': r,
                                 'auroc_obs': float(m.get('auroc', float('nan'))),
                                 'bacc_obs': float(m.get('bacc', float('nan'))),
                                 'train_val_gap': gap,
                                 'auroc_noise_detection': auroc_noise,
                                 'seconds': round(elapsed, 1)})
                    if verbose:
                        print(f'[{mode}] {t} ε={noisy.eps_actual:.3f} r{r}: '
                              f'AUROC={m.get("auroc", float("nan")):.3f}, '
                              f'розрив={gap:+.4f}, '
                              f'AUROC(виявлення шуму)={auroc_noise:.3f}, '
                              f'{elapsed:.0f} с', flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Зведення за режимами: середні показники та вартість."""
    if df.empty:
        return pd.DataFrame()
    g = (df.groupby('mode')
         .agg(n=('auroc_obs', 'size'),
              auroc_obs=('auroc_obs', 'mean'),
              bacc_obs=('bacc_obs', 'mean'),
              train_val_gap=('train_val_gap', 'mean'),
              auroc_noise_detection=('auroc_noise_detection', 'mean'),
              seconds_per_copy=('seconds', 'mean'))
         .reset_index())
    g['seconds_total'] = g['n'] * g['seconds_per_copy']
    return g


def compare(df: pd.DataFrame) -> pd.DataFrame:
    """Парне порівняння режимів на тих самих копіях.

    Копії в обох режимах породжені тим самим зерном, тому порівняння є парним, і
    різниця оцінюється критерієм знакових рангів Вілкоксона, як і решта
    порівнянь у роботі.
    """
    if df.empty or df['mode'].nunique() < 2:
        return pd.DataFrame()
    from scipy.stats import wilcoxon

    key = ['dataset', 'noise_type', 'eps_nominal', 'repeat']
    wide = df.pivot_table(index=key, columns='mode',
                          values=['auroc_obs', 'auroc_noise_detection', 'train_val_gap'])
    rows = []
    for metric in ('auroc_obs', 'auroc_noise_detection', 'train_val_gap'):
        a = wide[(metric, 'finetune')].to_numpy(dtype=float)
        b = wide[(metric, 'frozen')].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) < 3 or np.allclose(a, b):
            rows.append({'metric': metric, 'n_pairs': int(len(a)),
                         'finetune': float(np.mean(a)) if len(a) else float('nan'),
                         'frozen': float(np.mean(b)) if len(b) else float('nan'),
                         'delta': float(np.mean(a - b)) if len(a) else float('nan'),
                         'p_wilcoxon': float('nan')})
            continue
        p = float(wilcoxon(a, b).pvalue)
        rows.append({'metric': metric, 'n_pairs': int(len(a)),
                     'finetune': float(np.mean(a)), 'frozen': float(np.mean(b)),
                     'delta': float(np.mean(a - b)), 'p_wilcoxon': p})
    return pd.DataFrame(rows)
