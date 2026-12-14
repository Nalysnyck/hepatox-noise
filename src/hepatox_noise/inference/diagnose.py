"""Двоетапна процедура оцінювання базового профілю та повна діагностика набору.

Для реального набору даних еталонний профіль z₀ (п. 2.1.5, формула (2.1)) напряму
не спостерігається. Етап 1 дає грубу оцінку за ненормованими ознаками; етап 2
вилучає ⌈ε̂·n⌉ найпідозріліших сполук, повторно навчає ансамбль на очищеному
наборі та використовує отриманий профіль як ẑ₀ (п. 2.3.6).

Процедура не є очищенням даних: вилучення виконується лише для внутрішньої оцінки
базового профілю, а остаточна діагностика стосується вихідного набору.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Cfg
from ..data.bundle import DatasetBundle, subset_bundle
from ..training.ensemble import run_ensemble
from ..features.extract import extract_features, relative_features
from ..noise.clusters import configured_clusters
from ..training.meta import predict_meta
from ..models.meta.instance import InstanceNoiseModel


def _subset_bundle(bundle: DatasetBundle, keep: np.ndarray, cfg: Cfg) -> DatasetBundle:
    """Bundle без вилучених сполук — підмножина за спільним правилом."""
    return subset_bundle(bundle, keep, cfg, name=f'{bundle.name}_clean')


def diagnose_dataset(cfg: Cfg, bundle: DatasetBundle, meta_bundle: dict,
                     instance_model: InstanceNoiseModel | None = None,
                     verbose: bool = True, on_progress=None) -> dict:
    """Повна діагностика реального набору даних за двоетапною процедурою (п. 2.3.6).

    `on_progress(frac, message)` — необов'язковий зворотний виклик для звітування
    про поступ: процедура займає кілька хвилин, і без нього інтерфейс не може
    показати, на якій саме ітерації вона перебуває.
    """

    def say(frac: float, msg: str) -> None:
        if on_progress is not None:
            on_progress(frac, msg)
    dcfg = cfg['diagnose']['two_stage']
    tol = float(dcfg['tol'])
    max_iter = int(dcfg['max_iter'])
    damping = float(dcfg.get('damping', 0.5))
    y = bundle.y
    history: list[dict] = []

    # ---- етап 1: груба оцінка за ненормованими ознаками
    say(0.20, 'етап 1: навчаю ансамбль на вихідному наборі')
    run = run_ensemble(cfg, bundle, y, uid=f'{bundle.name}__diag0', seed=int(cfg['seed']))
    z, inst = extract_features(run, bundle, seed=int(cfg['seed']),
                               knn_k=int(cfg.ensemble['knn_consistency_k']),
                               cal_bins=int(cfg.ensemble['calibration_bins']),
                               clusters=configured_clusters(cfg, bundle))
    inst['noise_type'] = 'UNKNOWN'
    # еталонний профіль ще невідомий, тому застосовується модель етапу 1,
    # навчена на ненормованих ознаках (п. 2.3.6)
    stage1 = meta_bundle.get('stage1', meta_bundle)
    pred = predict_meta(stage1, {f'abs_{k}': v for k, v in z.items()} | dict(z))
    eps_prev = pred['eps_hat']
    s = (instance_model.predict(inst, type_proba=pred['type_proba'])
         if instance_model is not None else inst['loss_ens'].to_numpy())
    history.append({'stage': 0, 'eps_hat': eps_prev, **pred['type_proba']})
    say(0.35, f'етап 1: груба оцінка ε̂ = {eps_prev:.4f}, тип {pred["type_pred"]}')
    if verbose:
        print(f'[{bundle.name}] етап 1: eps={eps_prev:.4f} тип={pred["type_pred"]}', flush=True)

    eps0 = eps_prev          # оцінка етапу 1, ε̂⁽⁰⁾
    z0 = None
    converged = False
    for it in range(1, max_iter + 1):
        # ---- етап 2: вилучення найпідозріліших сполук та оцінка базового профілю
        #
        # Кількість вилучених сполук фіксована на ⌈ε̂⁽⁰⁾·n⌉ — за оцінкою *етапу 1*,
        # як приписує п. 2.3.6, а не за поточною оцінкою ε̂⁽ᵗ⁾. Це принципово:
        # перерахунок кількості за поточною оцінкою замикає позитивний зворотний
        # зв'язок (більше вилучень -> «чистіший» еталон -> більше відносне
        # відхилення (2.1) -> більша оцінка -> ще більше вилучень), і процедура
        # перестає збігатися. Між ітераціями змінюється лише *склад* вилученої
        # підмножини, оскільки показники sᵢ перераховуються за уточненим
        # розподілом типів шуму.
        k = int(np.ceil(max(eps0, 0.0) * bundle.n))
        k = min(k, bundle.n // 2)
        drop = np.argsort(-s)[:k] if k > 0 else np.array([], dtype=int)
        keep = np.setdiff1d(np.arange(bundle.n), drop)
        sub = _subset_bundle(bundle, keep, cfg)
        say(min(0.35 + 0.35 * it / max(max_iter, 1), 0.72),
            f'етап 2, ітерація {it}: оцінюю еталонний профіль на очищеній підмножині '
            f'({len(keep)} сполук)')
        run0 = run_ensemble(cfg, sub, sub.y, uid=f'{bundle.name}__base{it}', seed=int(cfg['seed']))
        z0, _ = extract_features(run0, sub, seed=int(cfg['seed']),
                                 knn_k=int(cfg.ensemble['knn_consistency_k']),
                                 cal_bins=int(cfg.ensemble['calibration_bins']),
                                 clusters=configured_clusters(cfg, sub))
        rel = relative_features(z, z0, float(cfg.meta['delta']))
        pred = predict_meta(meta_bundle, rel)
        s = (instance_model.predict(inst, type_proba=pred['type_proba'])
             if instance_model is not None else inst['loss_ens'].to_numpy())

        # Демпфування ітерації. Без нього процедура має позитивний зворотний
        # зв'язок: що більше підозрілих сполук вилучено, то «чистішим» виглядає
        # еталонний профіль, то більшим стає відносне відхилення (2.1) і сама
        # оцінка, що веде до вилучення ще більшої кількості сполук. Емпірично
        # оцінка зростала монотонно і не збігалася за три ітерації, всупереч
        # очікуванню п. 2.3.6. Усереднення з попереднім значенням перетворює
        # ітерацію на стискальне відображення.
        raw = float(pred['eps_hat'])
        eps_new = (1.0 - damping) * eps_prev + damping * raw if it > 1 else raw
        pred['eps_hat'] = eps_new
        history.append({'stage': it, 'eps_hat': eps_new, 'eps_raw': raw,
                        'n_removed': int(k), **pred['type_proba']})
        if verbose:
            print(f'[{bundle.name}] етап 2.{it}: eps={eps_new:.4f} '
                  f'(без демпфування {raw:.4f}, вилучено {k}) тип={pred["type_pred"]}',
                  flush=True)
        converged = abs(eps_new - eps_prev) < tol
        say(min(0.35 + 0.35 * it / max(max_iter, 1) + 0.03, 0.74),
            f'ітерація {it}: ε̂ = {eps_new:.4f}'
            + (' — процедура збіглася' if converged else ''))
        eps_prev = eps_new
        if converged:
            break

    pred['eps_hat'] = eps_prev
    inst['s_noisy'] = s
    return {'prediction': pred, 'instance': inst, 'features_abs': z, 'features_base': z0,
            'features_rel': relative_features(z, z0 or {}, float(cfg.meta['delta'])),
            'history': pd.DataFrame(history), 'converged': bool(converged),
            'n': int(bundle.n)}
