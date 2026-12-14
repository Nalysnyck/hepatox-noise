"""Feature Extraction Layer: оператор поведінкової характеризації (п. 2.3.2).

Будує вектор ознак z на рівні набору (шість блоків) та таблицю ознак рівня прикладу.
Шар не має доступу ні до структур, ні до істинних міток — лише до виходів ансамблю
та (для блоку 6) до матриці подібності, що не залежить від розмітки (п. 2.2.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .blocks import dynamics as dyn
from ..core import metrics as mx
from .blocks.spatial import spatial_features
from .blocks.structure import (asymmetry_block, cluster_concentration_block,
                        confident_error_block)

EPS = 1e-9


# ------------------------------------------- ознаки рівня прикладу для балу s_i

def instance_suspicion_features(y: np.ndarray,
                                oof: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Додаткові ознаки рівня прикладу для моделі ймовірності помилковості мітки.

    Поточна модель s_i досягає AUROC 0,734 за цілі 0,80. Бракує ознак, які прямо
    відповідають відомим критеріям виявлення помилкових міток:

      * `small_loss_agree` — частка моделей ансамблю, для яких приклад НЕ
        потрапляє в частину з найменшими втратами (критерій відбору чистих
        прикладів у методах на зразок co-teaching);
      * `cl_margin` — різниця між упевненістю в наявній мітці та в протилежній
        (ранжувальний бал у стилі confident learning);
      * `margin`, `uncertainty` — відстань прогнозу ансамблю від межі;
      * `model_disagree_label` — частка моделей, що голосують проти наявної мітки.
    """
    P = np.column_stack(list(oof.values()))                 # (n, K)
    ens = P.mean(axis=1)
    n, K = P.shape

    # для кожної моделі позначаємо приклади з найбільшими втратами
    big_loss = np.zeros((n, K), dtype=float)
    for j in range(K):
        L = mx.bce_per_example(y, P[:, j])
        thr = np.median(L)
        big_loss[:, j] = (L > thr).astype(float)

    p_label = np.where(y == 1, ens, 1.0 - ens)              # упевненість у наявній мітці
    votes_against = ((P >= 0.5).astype(int) != y[:, None]).mean(axis=1)

    return {
        'small_loss_agree': big_loss.mean(axis=1),
        'cl_margin': (1.0 - p_label) - p_label,
        'margin': np.abs(ens - 0.5),
        'uncertainty': 0.5 - np.abs(ens - 0.5),
        'model_disagree_label': votes_against,
    }


# ------------------------------------------------- блок 1: продуктивність і деградація

def performance_block(y: np.ndarray, oof: dict[str, np.ndarray],
                      trn: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    gaps: dict[str, float] = {}
    for m, p in oof.items():
        out.update(mx.classification_metrics(y, p, prefix=f'perf_{m}_'))
        tr = mx.classification_metrics(y, trn[m], prefix='')
        for k in ('auroc', 'bacc', 'logloss'):
            g = tr[k] - out[f'perf_{m}_{k}']
            if k == 'logloss':
                g = out[f'perf_{m}_{k}'] - tr[k]      # для втрат розрив має протилежний знак
            out[f'gap_{m}_{k}'] = float(g)
        gaps[m] = out[f'gap_{m}_auroc']
    # відношення розривів бустингу та лісу — одна з найінформативніших ознак (п. 2.3.2)
    if 'xgb' in gaps and 'rf' in gaps:
        out['gap_ratio_xgb_rf'] = float(gaps['xgb'] / (abs(gaps['rf']) + 0.01))
        out['gap_diff_xgb_rf'] = float(gaps['xgb'] - gaps['rf'])
    if 'knn' in oof and 'rf' in oof:
        out['perf_ratio_knn_rf'] = float(out['perf_knn_auroc'] / (out['perf_rf_auroc'] + EPS))
    aurocs = [out[f'perf_{m}_auroc'] for m in oof]
    out['perf_auroc_mean'] = float(np.mean(aurocs))
    out['perf_auroc_std'] = float(np.std(aurocs))
    out['perf_auroc_min'] = float(np.min(aurocs))
    out['perf_auroc_range'] = float(np.max(aurocs) - np.min(aurocs))
    return out


# ------------------------------------------------------- блок 2: розбіжність ансамблю

def disagreement_block(oof: dict[str, np.ndarray]) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    names = list(oof)
    P = np.column_stack([oof[m] for m in names])          # (n, K)
    var = P.var(axis=1)
    std = P.std(axis=1)
    mean_p = P.mean(axis=1)
    hard = (P >= 0.5).astype(int)
    vote = hard.mean(axis=1)
    disagree_votes = np.minimum(vote, 1 - vote) * 2        # 0 — одностайність, 1 — розкол

    out = {
        'dis_var_mean': float(var.mean()), 'dis_var_median': float(np.median(var)),
        'dis_var_std': float(var.std()), 'dis_var_p90': float(np.percentile(var, 90)),
        'dis_var_p95': float(np.percentile(var, 95)),
        'dis_high_frac': float((std > 0.25).mean()),
        'dis_vote_split_mean': float(disagree_votes.mean()),
        'dis_vote_split_frac': float((disagree_votes >= 0.8).mean()),
        'dis_entropy_mean': float(np.mean(-(np.clip(mean_p, EPS, 1) * np.log(np.clip(mean_p, EPS, 1))
                                            + np.clip(1 - mean_p, EPS, 1) * np.log(np.clip(1 - mean_p, EPS, 1))))),
    }
    # попарна узгодженість моделей
    from sklearn.metrics import cohen_kappa_score
    kappas, corrs = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            k = mx.safe(cohen_kappa_score, hard[:, i], hard[:, j], default=0.0)
            c = float(np.corrcoef(P[:, i], P[:, j])[0, 1]) if P[:, i].std() > EPS and P[:, j].std() > EPS else 0.0
            out[f'agree_kappa_{names[i]}_{names[j]}'] = k
            kappas.append(k)
            corrs.append(c if np.isfinite(c) else 0.0)
    out['agree_kappa_mean'] = float(np.mean(kappas))
    out['agree_kappa_min'] = float(np.min(kappas))
    out['agree_corr_mean'] = float(np.mean(corrs))
    inst = {'ens_var': var, 'ens_mean_prob': mean_p, 'ens_vote_split': disagree_votes}
    return out, inst


# ----------------------------------------------- блок 4: розподіл втрат на прикладах

def gaussian_mixture_1d(x: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Наближення розподілу сумішшю двох нормальних розподілів.

    Відстань між модами та вага другої моди прямо вказують на рівень шуму (п. 2.3.2).
    """
    import warnings

    from sklearn.mixture import GaussianMixture

    x = np.asarray(x, dtype=float).reshape(-1, 1)
    x = x[np.isfinite(x[:, 0])]
    if len(x) < 20:
        return {'gmm_w2': 0.0, 'gmm_mode_dist': 0.0, 'gmm_bic_gain': 0.0}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g2 = GaussianMixture(2, covariance_type='full', random_state=seed, n_init=2).fit(x)
            g1 = GaussianMixture(1, covariance_type='full', random_state=seed).fit(x)
        mu = g2.means_.ravel()
        order = np.argsort(mu)
        w = g2.weights_[order]
        mu = mu[order]
        sd = np.sqrt(g2.covariances_.ravel()[order])
        return {'gmm_w2': float(w[1]),
                'gmm_mode_dist': float((mu[1] - mu[0]) / (sd.mean() + EPS)),
                'gmm_bic_gain': float(g1.bic(x) - g2.bic(x))}
    except Exception:
        return {'gmm_w2': 0.0, 'gmm_mode_dist': 0.0, 'gmm_bic_gain': 0.0}


def loss_distribution_block(y: np.ndarray, oof: dict[str, np.ndarray],
                            seed: int = 0) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    from scipy.stats import kurtosis, skew

    out: dict[str, float] = {}
    losses = {m: mx.bce_per_example(y, p) for m, p in oof.items()}
    ens_mean = np.column_stack(list(oof.values())).mean(axis=1)
    losses['ens'] = mx.bce_per_example(y, ens_mean)
    for m, L in losses.items():
        out[f'loss_{m}_mean'] = float(L.mean())
        out[f'loss_{m}_std'] = float(L.std())
        out[f'loss_{m}_skew'] = float(skew(L)) if L.std() > EPS else 0.0
        out[f'loss_{m}_kurt'] = float(kurtosis(L)) if L.std() > EPS else 0.0
        out[f'loss_{m}_tail'] = float((L > L.mean() + 2 * L.std()).mean())
        out[f'loss_{m}_p95'] = float(np.percentile(L, 95))
        if m in ('ens', 'xgb', 'dmpnn'):
            for k, v in gaussian_mixture_1d(L, seed).items():
                out[f'loss_{m}_{k}'] = v
    inst = {'loss_ens': losses['ens']}
    return out, inst


# ------------------------------------------------------------- блок 5: калібрування

def calibration_block(y: np.ndarray, oof: dict[str, np.ndarray], n_bins: int = 10) -> dict[str, float]:
    out: dict[str, float] = {}
    for m, p in oof.items():
        out.update(mx.calibration_metrics(y, p, n_bins, prefix=f'cal_{m}_'))
    ens = np.column_stack(list(oof.values())).mean(axis=1)
    out.update(mx.calibration_metrics(y, ens, n_bins, prefix='cal_ens_'))
    out['cal_ece_mean'] = float(np.mean([out[f'cal_{m}_ece'] for m in oof]))
    out['cal_ece_max'] = float(np.max([out[f'cal_{m}_ece'] for m in oof]))
    return out


# -------------------------------------------------------- дескриптори набору даних

def dataset_descriptors(y: np.ndarray, S: np.ndarray) -> dict[str, float]:
    """log n, баланс класів та середня внутрішньонаборна подібність (п. 2.1.6, п. 2.3.6).

    Обчислюються виключно зі *спостережуваних* даних, тому доступні і для реального
    набору; еталонний (чистий) баланс класів не використовується як ознака, щоб
    класифікатор типу шуму не міг спиратися на тривіальний зсув балансу (п. 2.3.1).
    """
    n = len(y)
    return {'ds_log_n': float(np.log(n)), 'ds_pos_rate': float(y.mean()),
            'ds_mean_sim': float((S.sum() - np.trace(S)) / max(n * (n - 1), 1))}


# -------------------------------------------------------------------- головний виклик

def extract_features(run, bundle, seed: int = 0, knn_k: int = 10,
                     cal_bins: int = 10,
                     clusters: np.ndarray | None = None,
                     ) -> tuple[dict[str, float], pd.DataFrame]:
    """Повертає (вектор ознак рівня набору, таблиця ознак рівня прикладу)."""
    y = run.y_obs.astype(int)
    names = run.model_names
    oof = {m: run.outputs[m].oof_prob for m in names}
    trn = {m: run.outputs[m].train_prob_mean for m in names}
    S = bundle.sim_matrix

    feats: dict[str, float] = {}
    feats.update(dataset_descriptors(y, S))
    feats.update(performance_block(y, oof, trn))

    dis, inst_dis = disagreement_block(oof)
    feats.update(dis)

    inst_dyn: dict[str, np.ndarray] = {}
    for m in names:
        o = run.outputs[m]
        if not o.is_iterative or o.traj is None:
            continue
        d = dyn.instance_dynamics(o.traj, o.train_mask, y)
        feats.update(dyn.dataset_dynamics(d, o.val_loss_curves, prefix=f'dyn_{m}_'))
        for k, v in d.items():
            inst_dyn[f'{m}_{k}'] = v
    # усереднені ознаки динаміки по ітеративних моделях (стійкіші до вибору моделі)
    iter_models = [m for m in names if run.outputs[m].is_iterative]
    for k in ('aum', 'forgetting', 'confidence', 'variability'):
        cols = [inst_dyn[f'{m}_{k}'] for m in iter_models if f'{m}_{k}' in inst_dyn]
        if cols:
            inst_dyn[f'mean_{k}'] = np.nanmean(np.column_stack(cols), axis=1)

    ld, inst_loss = loss_distribution_block(y, oof, seed)
    feats.update(ld)
    feats.update(calibration_block(y, oof, cal_bins))

    ens_mean = inst_dis['ens_mean_prob']
    sp, inst_sp = spatial_features(y, ens_mean, S, knn_k)
    feats.update(sp)

    # блоки 7-9: сигнатури окремих типів шуму (ADR-0003)
    if clusters is None:
        clusters = bundle.clusters()
    feats.update(cluster_concentration_block(y, oof, clusters, seed=seed))
    feats.update(asymmetry_block(y, oof))
    feats.update(confident_error_block(y, oof))

    inst_susp = instance_suspicion_features(y, oof)

    inst = {'cid': bundle.table['cid'].values, 'label': y, **inst_dis, **inst_loss,
            **inst_sp, **inst_susp, **inst_dyn}
    for m in names:
        inst[f'oof_{m}'] = oof[m]
    inst_df = pd.DataFrame(inst)
    feats = {k: (0.0 if v is None or not np.isfinite(v) else float(v)) for k, v in feats.items()}
    return feats, inst_df


def relative_features(z: dict[str, float], z0: dict[str, float],
                      delta: float = 0.01) -> dict[str, float]:
    """Нормування (2.1): z̃ = (z − z₀) ⊘ (|z₀| + δ).

    Дескриптори самого набору (ds_*) не нормуються — вони входять у вектор ознак
    в абсолютному вигляді, щоб метамодель могла коригувати на розмір і баланс набору.
    """
    out: dict[str, float] = {}
    for k, v in z.items():
        if k.startswith('ds_'):
            out[k] = v
            continue
        b = z0.get(k, 0.0)
        out[f'rel_{k}'] = float((v - b) / (abs(b) + delta))
    return out
