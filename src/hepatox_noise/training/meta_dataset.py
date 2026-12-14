"""Конвеєр породження мета-прикладів: Data -> Noise -> Ensemble -> Features.

Один мета-приклад = один рядок таблиці мета-рівня, що відповідає комбінації
«набір x тип x рівень x повторення» (контракт Feature Extraction -> Meta, п. 2.4.1).

Усі представлення базового набору (ECFP4, дескриптори, графи, ембедінги, матриця
подібності, кластери Бутіни, батчі графів) обчислюються один раз на процес і
повторно використовуються для всіх зашумлених копій — тому конвеєр розпаралелюється
за базовими наборами, а не за окремими копіями.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Cfg, Paths, env_versions, set_seed
from ..data.bundle import dataset_meta, load_bundle
from .ensemble import run_ensemble, save_run
from ..features.extract import extract_features, relative_features
from ..noise.clusters import configured_clusters
from ..noise.inject import NoisySpec, make_noisy, noise_grid, save_spec

META_COLS_META = ('uid', 'dataset', 'noise_type', 'eps_nominal', 'eps_actual', 'repeat',
                  'seed', 'kappa', 'n', 'delta_pos_rate', 'elapsed_s')


def instance_dir(paths: Paths) -> Path:
    d = paths.experiments / 'instances'
    d.mkdir(parents=True, exist_ok=True)
    return d


def _bundle_for(cfg: Cfg, paths: Paths, dataset: str):
    bundle = load_bundle(cfg, paths, dataset)
    bundle.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])
    bundle.batch_seed = int(cfg['seed'])
    return bundle


def run_one(cfg: Cfg, paths: Paths, bundle, spec: NoisySpec, clusters: np.ndarray | None,
            save_artifacts: bool = True,
            on_event=None) -> tuple[dict[str, float], dict[str, float], pd.DataFrame]:
    """Породжує зашумлену копію, навчає ансамбль, обчислює ознаки.

    Повертає (ознаки рівня набору, рядок метаданих, таблиця ознак рівня прикладу).
    """
    t0 = time.time()
    copy_ = make_noisy(bundle, spec, clusters, dict(cfg['noise']))
    run = run_ensemble(cfg, bundle, copy_.y_obs, spec.uid, seed=spec.seed,
                       on_event=on_event)
    z, inst = extract_features(run, bundle, seed=spec.seed,
                               knn_k=int(cfg.ensemble['knn_consistency_k']),
                               cal_bins=int(cfg.ensemble['calibration_bins']),
                               clusters=clusters)
    inst['is_noisy'] = copy_.mask
    inst['label_true'] = copy_.y_true
    inst['uid'] = spec.uid
    inst['dataset'] = spec.dataset
    inst['noise_type'] = spec.noise_type
    inst['eps_actual'] = copy_.eps_actual

    if save_artifacts:
        d = save_run(paths.experiments, run, bundle.table, copy_.mask,
                     metrics={k: v for k, v in z.items() if k.startswith('perf_')})
        save_spec(d / 'spec.json', copy_)
        inst.to_parquet(instance_dir(paths) / f'{spec.uid}.parquet', index=False)

    meta = {'uid': spec.uid, 'dataset': spec.dataset, 'noise_type': spec.noise_type,
            'eps_nominal': spec.eps_nominal, 'eps_actual': copy_.eps_actual,
            'repeat': spec.repeat, 'seed': spec.seed,
            'kappa': float(spec.params.get('kappa', np.nan)),
            'n': int(bundle.n), 'delta_pos_rate': float(copy_.extra['delta_pos_rate']),
            'elapsed_s': round(time.time() - t0, 2),
            **{f'struct_{k}': v for k, v in spec.params.items()
               if k in ('f_in', 'p_out', 'n_clusters_chosen', 'in_cluster_flip_share')}}
    return z, meta, inst


def generate_for_dataset(cfg: Cfg, paths: Paths, dataset: str,
                         limit: int | None = None, verbose: bool = True,
                         on_event=None) -> pd.DataFrame:
    """Повна сітка шуму для одного базового набору -> таблиця мета-прикладів.

    `on_event(dict)` — необов'язковий зворотний виклик про хід сітки. Без нього
    поведінка не змінюється: `verbose` і далі друкує ті самі рядки. Потрібен
    веб-застосункові, бо прогін сітки триває години, і без подій інтерфейс не
    може показати ні поточну комбінацію, ні метрики окремих моделей.
    """
    set_seed(int(cfg['seed']))
    bundle = _bundle_for(cfg, paths, dataset)
    if verbose:
        print(f'[{dataset}] n={bundle.n} pos_rate={bundle.y.mean():.3f}', flush=True)

    clusters = configured_clusters(cfg, bundle)
    specs = noise_grid(cfg, dataset, seed0=int(cfg['seed']))
    if limit:
        specs = specs[:limit]
    if on_event is not None:
        on_event({'kind': 'grid_start', 'dataset': dataset, 'total': len(specs),
                  'n': int(bundle.n), 'pos_rate': float(bundle.y.mean())})

    # Відновлюваність: уже обчислені мета-приклади зберігаються поштучно і при
    # повторному запуску не перераховуються. Довгий нічний прогін тому можна
    # перервати й продовжити без утрати зробленого.
    cache_dir = paths.experiments / 'meta_cache' / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    z0: dict[str, float] | None = None
    raw_feats: list[dict] = []
    n_cached = 0
    for i, spec in enumerate(specs):
        cp = cache_dir / f'{spec.uid}.json'
        z = meta = None
        from_cache = False
        if cp.exists():
            try:
                payload = json.loads(cp.read_text(encoding='utf-8'))
                z, meta = payload['z'], payload['meta']
                from_cache = True
                n_cached += 1
            except Exception:
                cp.unlink(missing_ok=True)
        if on_event is not None:
            on_event({'kind': 'spec_start', 'dataset': dataset, 'uid': spec.uid,
                      'index': i, 'total': len(specs), 'noise_type': spec.noise_type,
                      'eps_nominal': spec.eps_nominal, 'repeat': spec.repeat,
                      'from_cache': from_cache})
        if not from_cache:
            z, meta, _ = run_one(cfg, paths, bundle, spec, clusters, on_event=on_event)
            cp.write_text(json.dumps({'z': z, 'meta': meta}), encoding='utf-8')

        if spec.noise_type == 'CLEAN':
            z0 = z
            (paths.model_input / f'baseline_{dataset}.json').write_text(
                json.dumps(z, indent=2), encoding='utf-8')
        raw_feats.append(z)
        rows.append(meta)
        if on_event is not None:
            on_event({'kind': 'spec_done', 'dataset': dataset, 'uid': spec.uid,
                      'index': i, 'total': len(specs), 'noise_type': spec.noise_type,
                      'eps_nominal': spec.eps_nominal,
                      'eps_actual': meta.get('eps_actual'),
                      'elapsed_s': meta.get('elapsed_s'), 'from_cache': from_cache})
        if verbose:
            tag = 'з кешу' if from_cache else f'{meta["elapsed_s"]}s'
            print(f'[{dataset}] {i + 1}/{len(specs)} {spec.noise_type} '
                  f'eps={spec.eps_nominal:.3f} ({tag})', flush=True)

    assert z0 is not None, 'еталонний профіль (CLEAN) не обчислено'
    if verbose and n_cached:
        print(f'[{dataset}] взято з кешу: {n_cached}/{len(specs)}', flush=True)
    out = []
    for meta, z in zip(rows, raw_feats):
        rel = relative_features(z, z0, float(cfg.meta['delta']))
        out.append({**meta, **{f'abs_{k}': v for k, v in z.items()}, **rel})
    df = pd.DataFrame(out)
    df.attrs['dataset_meta'] = dataset_meta(dataset, bundle.table)
    path = paths.model_input / f'meta_{dataset}.parquet'
    df.to_parquet(path, index=False)
    (paths.model_input / f'env_{dataset}.json').write_text(
        json.dumps({'versions': env_versions(), 'config': dict(cfg),
                    'dataset_meta': dataset_meta(dataset, bundle.table)},
                   indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    if on_event is not None:
        on_event({'kind': 'grid_done', 'dataset': dataset, 'rows': int(len(df)),
                  'path': str(path), 'from_cache': n_cached})
    if verbose:
        print(f'[{dataset}] saved {len(df)} meta-examples -> {path}', flush=True)
    return df


def collect_meta_table(paths: Paths, datasets: list[str]) -> pd.DataFrame:
    """Склеює таблиці мета-прикладів усіх базових наборів."""
    frames = []
    for d in datasets:
        p = paths.model_input / f'meta_{d}.parquet'
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError('there is no meta-example table at all')
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(paths.model_input / 'meta_all.parquet', index=False)
    return df


def collect_from_cache(cfg: Cfg, paths: Paths, dataset: str,
                       verbose: bool = True) -> pd.DataFrame | None:
    """Складає таблицю мета-прикладів із поштучного кешу, не чекаючи кінця прогону.

    Довга генерація пише кожен обчислений мета-приклад окремим файлом, а зведену
    таблицю — лише після повного проходу сітки. Якщо прогін обмежений часом (а не
    повнотою сітки), результат лишався б недоступним. Ця функція збирає таблицю з
    того, що вже обчислено.

    Оскільки порядок обходу сітки перемішано (`noise.shuffle_grid`), часткова
    вибірка збалансована за типами й рівнями шуму, а не зсунута до перших значень.
    """
    cache_dir = paths.experiments / 'meta_cache' / dataset
    if not cache_dir.exists():
        return None
    specs = noise_grid(cfg, dataset, seed0=int(cfg['seed']))
    by_uid = {s.uid: s for s in specs}

    rows, feats = [], []
    z0: dict[str, float] | None = None
    for cp in sorted(cache_dir.glob('*.json')):
        if cp.stem not in by_uid:
            continue                      # залишок від іншої конфігурації сітки
        try:
            payload = json.loads(cp.read_text(encoding='utf-8'))
        except Exception:
            continue
        z, meta = payload['z'], payload['meta']
        if meta.get('noise_type') == 'CLEAN':
            z0 = z
        rows.append(meta)
        feats.append(z)

    if z0 is None:
        # без еталонного профілю відносні ознаки (2.1) не визначені
        bp = paths.model_input / f'baseline_{dataset}.json'
        if not bp.exists():
            if verbose:
                print(f'[{dataset}] немає еталонного профілю — пропускаю', flush=True)
            return None
        z0 = json.loads(bp.read_text(encoding='utf-8'))

    out = []
    for meta, z in zip(rows, feats):
        rel = relative_features(z, z0, float(cfg.meta['delta']))
        out.append({**meta, **{f'abs_{k}': v for k, v in z.items()}, **rel})
    if not out:
        return None
    df = pd.DataFrame(out)
    df.to_parquet(paths.model_input / f'meta_{dataset}.parquet', index=False)
    if verbose:
        n_noisy = int((df['noise_type'] != 'CLEAN').sum())
        print(f'[{dataset}] зібрано {len(df)} мета-прикладів ({n_noisy} зашумлених) '
              f'із {len(specs)} у повній сітці', flush=True)
    return df
