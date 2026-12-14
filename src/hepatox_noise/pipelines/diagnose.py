"""Конвеєр діагностики: готовий набір -> перелік підозрілих сполук і кластерів.

Це той конвеєр, по якому користувач проходить у веб-застосунку після
завантаження набору. Він **не навчає** моделей верхнього рівня — він застосовує
вже навчені, тому триває хвилини, а не години.

Два кроки варті окремої згадки.

`two_stage` — двоетапна процедура оцінювання базового профілю (п. 2.3.6). Її
хід віддається подіями покроково: без цього інтерфейс показував би одну смугу
на кілька хвилин, тоді як насправді процедура виконує до 12 ітерацій і на
кожній переучує весь ансамбль. Саме тут видно «поточну ітерацію», яку має
показувати вкладка тренування.

`clusters` — перестановковий тест із поправкою на множинність порівнянь. Крок
необов'язковий: якщо кластерів із достатнім розміром немає, діагностика рівня
набору лишається чинною, і зривати через це прогін немає підстав.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.events import Kind
from .base import Context, Pipeline, Step, StepSpec

GROUP_LOAD = 'Preparation'
GROUP_ESTIMATE = 'Estimation'
GROUP_REPORT = 'Results'


def _ensemble_sink(ctx: Context, step: str):
    """Перекладає події ансамблю (модель, фолда, метрики) у шину конвеєра."""
    def sink(ev: dict) -> None:
        kind = ev.get('kind')
        if kind == 'model_start':
            ctx.bus.emit(Kind.MODEL_METRICS, f'{ev["model"]}: training',
                         step=step, model=ev['model'], state='started',
                         index=ev.get('index'), total=ev.get('total'))
        elif kind == 'fold':
            ctx.bus.emit(Kind.MODEL_FOLD,
                         f'{ev["model"]}: fold {ev["fold"]}, '
                         f'AUROC {ev["val_auroc"]:.3f}',
                         step=step, **ev)
        elif kind == 'model_done':
            ctx.bus.emit(Kind.MODEL_METRICS, f'{ev["model"]}: done',
                         step=step, model=ev['model'], state='done',
                         is_iterative=ev.get('is_iterative'))
    return sink


# ------------------------------------------------------------------- кроки

def step_load_model(ctx: Context) -> dict[str, Any]:
    """Завантажує навчені моделі верхнього рівня."""
    from ..models.meta.instance import InstanceNoiseModel
    from ..training.meta import load_meta_model

    meta = load_meta_model(ctx.paths)
    ctx.log(f'meta-model architecture: {meta["arch"]}, '
            f'{len(meta["feature_cols"])} features', step='load_model')
    inst_path = ctx.paths.models / 'instance_model.joblib'
    inst = InstanceNoiseModel.load(inst_path) if inst_path.exists() else None
    if inst is None:
        ctx.log('no instance-level model — the score s_i will be taken from the '
                'ensemble loss',
                step='load_model')
    return {'meta_bundle': meta, 'instance_model': inst}


def step_load_dataset(ctx: Context) -> dict[str, Any]:
    """Бере набір: з контексту, із прийнятих (08) або з еталонних (03).

    Порядок саме такий. Прийняті набори перевіряються першими, бо назву для
    них вибирає користувач, і вона може збігтися з назвою еталонного; у такому
    разі діагностувати треба те, що людина щойно завантажила, а не однойменний
    набір записки.
    """
    if 'bundle' in ctx:
        return {'bundle': ctx['bundle']}
    import pandas as pd

    from ..data.bundle import bundle_from_frame, load_bundle

    name = ctx.params['dataset']
    uploaded = ctx.paths.datasets / f'{name}.parquet'
    if 'table' in ctx:
        bundle = bundle_from_frame(ctx.cfg, name, ctx['table'])
    elif uploaded.exists():
        ctx.log(f'dataset uploaded by the user: {uploaded.name}',
                step='load_dataset')
        bundle = bundle_from_frame(ctx.cfg, name, pd.read_parquet(uploaded))
    else:
        bundle = load_bundle(ctx.cfg, ctx.paths, name)
    bundle.batch_size = int(ctx.cfg.ensemble['dmpnn']['batch_size'])
    bundle.batch_seed = int(ctx.cfg['seed'])
    ctx.log(f'{name}: n={bundle.n}, positive rate {bundle.y.mean():.3f}',
            step='load_dataset')
    return {'bundle': bundle}


def step_drop_training(ctx: Context) -> dict[str, Any]:
    """Вилучає сполуки, що вже входили в навчальні дані метамоделі.

    Навіщо. Еталонні набори шару 03_primary перетинаються з навчальними
    джерелами на 79-100 % (ADR-0011): клінічний корпус зведено з `dilirank`,
    `dilist`, `dilirank2` і `liew`, панелі походять із тієї самої бібліотеки
    скринінгу, що `tox21_srmmp` і `hepatox_pc`. Діагностика такого набору без
    вилучення є діагностикою навчальних даних, і оцінка ε̂ виходить
    оптимістично зміщеною на невідому величину.

    Чого цей крок **не** робить. Він не перетворює набір на відкладений.
    Метамодель бачила профіль ансамблю, обчислений на повному наборі; залишок
    є його частиною, і базовий профіль z₀ для нього інший, ніж був би для
    незалежного набору. Крок прибирає пряме повторення сполук — не статистичну
    спорідненість.

    Чому результат перевіряється тими самими правилами, що й завантаження.
    Після вилучення 90 % набору лишається інша задача: інший обсяг, інший
    баланс класів, інший розподіл каркасів. Рівень шуму оцінено на наборах
    обсягом 500-2500 сполук, і мовчки видати оцінку для 7 сполук означало б
    видати число, якому немає підстав вірити. Тому застосовується
    `check_composition` — та сама перевірка, що й на прийманні.
    """
    import numpy as np

    from ..data.bundle import subset_bundle
    from ..data.training_overlap import not_in_training, training_keys
    from ..ingestion.stages import check_composition

    bundle = ctx['bundle']
    train = training_keys(ctx.cfg, ctx.paths)
    if not train:
        ctx.log('the training sources are not on disk, so the overlap cannot be '
                'established: the dataset is diagnosed as given',
                step='drop_training')
        return {'bundle': bundle, 'dedup': {'checked': False}}

    mask = not_in_training(bundle.table, train).to_numpy()
    n_before, n_kept = int(len(mask)), int(mask.sum())
    n_dropped = n_before - n_kept
    share = n_dropped / n_before if n_before else 0.0

    ctx.bus.emit(Kind.STEP_PROGRESS,
                 f'{n_dropped} of {n_before} compounds ({share:.1%}) are already in '
                 f'the training data; {n_kept} remain',
                 step='drop_training', n_before=n_before, n_dropped=n_dropped,
                 n_kept=n_kept, fraction_dropped=round(share, 4),
                 n_training_compounds=len(train), done=1, total=1, fraction=1.0)

    if n_dropped == 0:
        ctx.log('no compound of this dataset occurs in the training data',
                step='drop_training')
        return {'bundle': bundle, 'dedup': {'checked': True, 'n_before': n_before,
                                            'n_dropped': 0, 'n_kept': n_kept}}

    if n_kept == 0:
        raise ValueError(
            f'every one of the {n_before} compounds is already in the training '
            f'data: nothing remains to diagnose. This dataset is training data '
            f'under another name — use testing, which measures the error where '
            f'the true noise level is known.')

    sub = subset_bundle(bundle, np.flatnonzero(mask), ctx.cfg,
                        name=f'{bundle.name}_untrained')
    st = check_composition(sub.table)
    if not st.ok:
        raise ValueError(
            f'{n_kept} of {n_before} compounds remain after the training ones '
            f'were removed, and that remainder is not diagnosable: {st.error}. '
            f'The estimate is not produced, because on this remainder it would '
            f'not mean what it claims to.')
    for w in st.warnings:
        ctx.log(w, step='drop_training')

    ctx.log(f'{n_kept} compounds remain, positive rate '
            f'{sub.table["label"].astype(int).mean():.3f}', step='drop_training')
    return {'bundle': sub,
            'dedup': {'checked': True, 'n_before': n_before,
                      'n_dropped': n_dropped, 'n_kept': n_kept,
                      'fraction_dropped': round(share, 4)}}


def step_two_stage(ctx: Context) -> dict[str, Any]:
    """Двоетапна процедура: оцінка ε̂ та розподілу типів шуму (п. 2.3.6)."""
    from ..inference.diagnose import diagnose_dataset

    max_iter = int(ctx.cfg['diagnose']['two_stage']['max_iter'])

    def on_progress(frac: float, message: str) -> None:
        ctx.bus.emit(Kind.META_ITERATION, message, step='two_stage',
                     fraction=float(frac), max_iter=max_iter)

    res = diagnose_dataset(ctx.cfg, ctx['bundle'], ctx['meta_bundle'],
                           instance_model=ctx['instance_model'],
                           verbose=False, on_progress=on_progress)
    pred = res['prediction']
    hist = res['history']
    ctx.bus.emit(Kind.META_METRICS,
                 f'ε̂ = {pred["eps_hat"]:.4f} '
                 f'[{pred["eps_lo"]:.4f}; {pred["eps_hi"]:.4f}], '
                 f'type {pred["type_pred"]}',
                 step='two_stage', eps_hat=pred['eps_hat'],
                 eps_lo=pred['eps_lo'], eps_hi=pred['eps_hi'],
                 type_pred=pred['type_pred'], type_proba=pred['type_proba'],
                 converged=res['converged'], n_iterations=int(len(hist)))
    if not res['converged']:
        ctx.log(f'the procedure did not converge within {max_iter} iterations — '
                f'the estimate should be read with a wider interval', step='two_stage')
    return {'diagnosis': res, 'instance_table': res['instance'],
            'prediction': pred}


def step_clusters(ctx: Context) -> dict[str, Any]:
    """Підозрілі кластери: перестановковий тест із поправкою Бенджаміні — Хохберга."""
    import numpy as np

    from ..inference.clusters import suspicious_clusters
    from ..noise.clusters import configured_clusters

    bundle, inst = ctx['bundle'], ctx['instance_table']
    s = (ctx['instance_model'].predict(inst, type_proba=ctx['prediction']['type_proba'])
         if ctx['instance_model'] is not None else inst['loss_ens'].to_numpy())
    clusters = configured_clusters(ctx.cfg, bundle)
    dcfg = ctx.cfg['diagnose']
    tab = suspicious_clusters(bundle.smiles, np.asarray(s), clusters,
                              n_perm=int(dcfg.get('n_perm', 10000)),
                              q=float(dcfg.get('fdr_q', 0.05)),
                              seed=int(ctx.cfg['seed']))
    ctx.log(f'clusters flagged: {len(tab)}', step='clusters')
    return {'suspicion': np.asarray(s), 'clusters': clusters, 'clusters_table': tab}


def step_audit(ctx: Context) -> dict[str, Any]:
    """Ранжований перелік сполук із причинами — те, що йде куратору."""
    from ..inference.audit import audit_summary, build_audit

    tab = build_audit(ctx['instance_table'], ctx['bundle'].smiles,
                      eps_hat=float(ctx['prediction']['eps_hat']),
                      instance_model=ctx['instance_model'],
                      clusters=ctx.get('clusters'),
                      clusters_tab=ctx.get('clusters_table'))
    eps = float(ctx['prediction']['eps_hat'])
    summary = audit_summary(tab, eps)
    ctx.log(f'queued for review: {len(tab)} compounds, '
            f'{summary.get("n_high", 0)} at high priority', step='audit')
    return {'audit': tab, 'audit_summary': summary}


def step_save(ctx: Context) -> dict[str, Any]:
    """Складає результати прогону в його каталог."""
    paths: dict[str, str] = {}
    audit = ctx['audit']
    audit.to_parquet(ctx.run_dir / 'audit.parquet', index=False)
    paths['audit'] = str(ctx.run_dir / 'audit.parquet')
    ctx.artifact(ctx.run_dir / 'audit.parquet', kind='audit', step='save')

    ct = ctx.get('clusters_table')
    if ct is not None and len(ct):
        ct.to_csv(ctx.run_dir / 'clusters.csv', index=False)
        paths['clusters'] = str(ctx.run_dir / 'clusters.csv')
        ctx.artifact(ctx.run_dir / 'clusters.csv', kind='clusters', step='save')

    res = ctx['diagnosis']
    summary = {
        'run_id': ctx.run_id,
        'dataset': ctx.params.get('dataset') or ctx['bundle'].name,
        'n': int(res['n']),
        'prediction': {k: v for k, v in ctx['prediction'].items()
                       if k in ('eps_hat', 'eps_lo', 'eps_hi', 'type_pred',
                                'type_proba', 'arch')},
        'converged': bool(res['converged']),
        'dedup': ctx.get('dedup') or {'checked': False},
        'history': res['history'].to_dict(orient='records'),
        'audit_summary': ctx['audit_summary'],
        'n_clusters_flagged': int(len(ct)) if ct is not None else 0,
    }
    sp = ctx.run_dir / 'summary.json'
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                  encoding='utf-8')
    ctx.artifact(sp, kind='summary', step='save')
    paths['summary'] = str(sp)
    return {'summary': summary, 'result_paths': paths}


# ---------------------------------------------------------------- конвеєр

STEPS = [
    Step(StepSpec('load_model', 'Loading the trained models',
                  'the noise-level meta-model, the type classifier and the '
                  'instance-level model from layer 06_models',
                  produces=('meta_bundle', 'instance_model'), group=GROUP_LOAD),
         step_load_model),
    Step(StepSpec('load_dataset', 'Loading the dataset',
                  'the contract table and the four molecular representations',
                  produces=('bundle',), group=GROUP_LOAD), step_load_dataset),
    Step(StepSpec('drop_training', 'Removing compounds seen in training',
                  'compounds whose canonical InChI key occurs in the data the '
                  'meta-model was trained on are dropped, and what remains is '
                  'checked against the same admissibility rules as an upload',
                  requires=('bundle',), produces=('bundle', 'dedup'),
                  group=GROUP_LOAD), step_drop_training),
    Step(StepSpec('two_stage', 'Two-stage estimation',
                  'the ensemble on the dataset as given yields a rough ε̂; '
                  'removing the ⌈ε̂·n⌉ most suspicious compounds and retraining '
                  'then yields the baseline profile ẑ₀, against which the '
                  'estimate is refined until it converges (§ 2.3.6)',
                  requires=('bundle', 'meta_bundle', 'instance_model'),
                  produces=('diagnosis', 'instance_table', 'prediction'),
                  group=GROUP_ESTIMATE), step_two_stage),
    Step(StepSpec('clusters', 'Suspicious clusters',
                  'a permutation test for suspicion concentrated in clusters '
                  'of similar structures, corrected for multiple comparisons',
                  requires=('bundle', 'instance_table', 'prediction'),
                  produces=('suspicion', 'clusters', 'clusters_table'),
                  group=GROUP_REPORT, optional=True), step_clusters),
    Step(StepSpec('audit', 'Review queue',
                  'a ranked list of compounds with the reason for each '
                  'suspicion and a priority tier — a form a curator can act on',
                  requires=('instance_table', 'prediction', 'bundle'),
                  produces=('audit', 'audit_summary'), group=GROUP_REPORT),
         step_audit),
    Step(StepSpec('save', 'Saving the results',
                  'the run summary, the review queue and the cluster list',
                  requires=('audit', 'audit_summary', 'diagnosis', 'prediction'),
                  produces=('summary', 'result_paths'),
                  artifacts=('summary.json', 'audit.parquet', 'clusters.csv'),
                  group=GROUP_REPORT), step_save),
]


def build() -> Pipeline:
    return Pipeline(
        'diagnose', 'Dataset diagnosis',
        STEPS, inputs=(),
        description='Applies the trained upper-level models to a dataset: '
                    'estimates the level and the mechanism of label noise, '
                    'and finds the suspicious compounds and their clusters.')
