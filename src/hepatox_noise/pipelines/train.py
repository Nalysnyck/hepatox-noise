"""Конвеєр навчання: базові набори -> мета-приклади -> моделі верхнього рівня.

Це найдовший конвеєр системи: повна сітка «набір x тип x рівень x повтор»
означає сотні прогонів ансамблю. Тому він влаштований так, щоб його можна було
перервати й продовжити: кожен обчислений мета-приклад лягає окремим файлом у
кеш, і повторний запуск його не перераховує. Крок `generate` повідомляє про
кожну комбінацію сітки й про кожну фолду кожної моделі — саме ці події
вкладка тренування показує як поточну ітерацію та точність моделей.

Відбір архітектури метамоделі (`select`) виконується **за схемою «виключити
один набір»**, а не на тих самих даних, на яких модель навчалася: інакше
порівняння архітектур міряло б здатність запам'ятати набори, а не узагальнити
на новий.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.events import Kind
from .base import Context, Pipeline, Step, StepSpec

GROUP_GENERATE = 'Meta-example generation'
GROUP_TRAIN = 'Upper-level training'
GROUP_EVAL = 'Evaluation'


def _grid_sink(ctx: Context, step: str):
    """Події сітки й ансамблю -> шина конвеєра."""
    state = {'total': 0, 'done': 0}

    def sink(ev: dict) -> None:
        kind = ev.get('kind')
        if kind == 'grid_start':
            state['total'] = int(ev['total'])
            state['done'] = 0
            ctx.bus.emit(Kind.STEP_PROGRESS,
                         f'{ev["dataset"]}: {ev["total"]} grid combinations, '
                         f'n={ev["n"]}', step=step, done=0, total=ev['total'],
                         fraction=0.0, dataset=ev['dataset'])
        elif kind == 'spec_start':
            ctx.bus.emit(Kind.STEP_PROGRESS,
                         f'{ev["index"] + 1}/{ev["total"]} {ev["noise_type"]} '
                         f'ε={ev["eps_nominal"]:.3f}'
                         + (' (from cache)' if ev.get('from_cache') else ''),
                         step=step, done=ev['index'], total=ev['total'],
                         fraction=ev['index'] / max(ev['total'], 1), **ev)
        elif kind == 'spec_done':
            state['done'] = int(ev['index']) + 1
            ctx.bus.emit(Kind.META_ITERATION,
                         f'done {state["done"]}/{ev["total"]}: '
                         f'{ev["noise_type"]} ε_actual={ev.get("eps_actual", 0) or 0:.3f}',
                         step=step, done=state['done'], total=ev['total'],
                         fraction=state['done'] / max(ev['total'], 1), **ev)
        elif kind == 'fold':
            ctx.bus.emit(Kind.MODEL_FOLD,
                         f'{ev["model"]}: fold {ev["fold"]}, '
                         f'AUROC {ev["val_auroc"]:.3f}', step=step, **ev)
        elif kind in ('model_start', 'model_done'):
            ctx.bus.emit(Kind.MODEL_METRICS, f'{ev["model"]}: '
                         + ('training' if kind == 'model_start' else 'done'),
                         step=step, model=ev['model'],
                         state='started' if kind == 'model_start' else 'done',
                         **{k: v for k, v in ev.items() if k not in ('kind', 'model')})
        elif kind == 'grid_done':
            ctx.bus.emit(Kind.STEP_PROGRESS,
                         f'{ev["dataset"]}: {ev["rows"]} meta-examples',
                         step=step, done=state['total'], total=state['total'],
                         fraction=1.0, **ev)
    return sink


# ------------------------------------------------------------------- кроки

def _num(v: Any) -> float | None:
    """NaN у JSON неприпустимий, а порожнє поле читається однозначно."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def step_generate(ctx: Context) -> dict[str, Any]:
    """Повна сітка шуму для кожного базового набору."""
    from ..training.meta_dataset import generate_for_dataset

    datasets = ctx.params.get('datasets') or list(ctx.cfg.data['base_datasets'])
    sink = _grid_sink(ctx, 'generate')
    frames = {}
    for i, name in enumerate(datasets):
        ctx.log(f'dataset {i + 1}/{len(datasets)}: {name}', step='generate')
        frames[name] = generate_for_dataset(
            ctx.cfg, ctx.paths, name, limit=ctx.params.get('limit'),
            verbose=False, on_event=sink)
    return {'datasets': datasets, 'per_dataset': frames}


def step_collect(ctx: Context) -> dict[str, Any]:
    """Склеює таблиці мета-прикладів усіх наборів в одну навчальну вибірку.

    Перелік наборів зазвичай дає крок породження. Але збирання з кешу без
    повторного породження — штатний режим (`hepatox harvest`): сітка на
    девʼять наборів вимагає 1305 комбінацій, кожна з яких є повним навчанням
    ансамблю, тож повторювати вже пораховане немає сенсу. Тому за відсутності
    кроку породження перелік береться з параметрів прогону, а далі з профілю.
    """
    from ..training.meta_dataset import collect_meta_table

    datasets = (ctx.get('datasets')
                or ctx.params.get('datasets')
                or list(ctx.cfg.data['base_datasets']))
    df = collect_meta_table(ctx.paths, datasets)
    if not len(df):
        raise FileNotFoundError(
            f'no cached meta-examples for: {", ".join(datasets)}; '
            f'the generation step must run first')
    ctx.log(f'meta-examples: {len(df)} from {df["dataset"].nunique()} datasets',
            step='collect')
    ctx.artifact(ctx.paths.model_input / 'meta_all.parquet', kind='meta_table',
                 step='collect')
    return {'meta_table': df}


def step_select(ctx: Context) -> dict[str, Any]:
    """Порівнює архітектури метамоделі за схемою «виключити один набір»."""
    from ..training.meta import lodo_evaluate, pick_architecture, summarize_lodo

    from ..evaluation import schemes as sp

    df = ctx['meta_table']
    scheme = str(ctx.params.get('scheme') or 'lodo_oe')
    # Матриця перетину мусить покривати саме ті набори, що беруть участь у
    # розбиттях. Кеш у 02_interim може лишитися від іншого складу даних, і
    # тоді правило виключення не виключає нічого: схема називається lodo_oe,
    # а поводиться як lodo, і показники виходять кращими, ніж є насправді.
    # Саме цю різницю ADR-0006 і вимірював.
    ds = sorted(set(df['dataset'].astype(str)))
    overlap = sp.load_overlap(ctx.paths, ds, cfg=ctx.cfg) \
        if scheme == 'lodo_oe' else None

    # Порівняння архітектур — найдовша частина навчання: девʼять розбиттів
    # на пʼять архітектур, кожне з яких є повним підганянням метамоделі.
    # Без зворотного виклику крок мовчить десятки хвилин, і в інтерфейсі це
    # не відрізнити від зависання, а скасувати його неможливо.
    def after_split(i: int, total: int, held: str, rows: Any) -> bool:
        ctx.progress('select', i, total, f'held out {held}')
        if ctx.cancelled:
            ctx.log(f'cancelled after {i} of {total} splits', step='select')
            return False
        return True

    metrics, _preds = lodo_evaluate(ctx.cfg, df, scheme=scheme,
                                    overlap=overlap, on_split=after_split)
    if ctx.cancelled:
        raise RuntimeError('training cancelled on request')
    if not len(metrics):
        raise RuntimeError(f'scheme {scheme} produced no usable split')

    primary = scheme
    summary = summarize_lodo(metrics)
    arch = pick_architecture(summary)
    for _, r in summary.iterrows():
        mae, picp = r.get('mae'), r.get('picp')
        ctx.bus.emit(Kind.META_METRICS,
                     f'{r["arch"]}: MAE {mae:.4f}, coverage {picp:.3f}'
                     if mae == mae and picp == picp
                     else f'{r["arch"]}: type classification',
                     step='select', arch=str(r['arch']),
                     mae=_num(mae), picp=_num(picp), r2=_num(r.get('r2')),
                     mpiw=_num(r.get('mpiw')),
                     type_bacc=_num(r.get('type_bacc')),
                     scheme=primary, chosen=bool(r['arch'] == arch))
    ctx.log(f'architecture {arch} selected under scheme {primary}', step='select')
    mp = ctx.paths.reporting / 'lodo_metrics.csv'
    metrics.to_csv(mp, index=False)
    ctx.artifact(mp, kind='metrics', step='select')
    return {'lodo_metrics': metrics, 'lodo_summary': summary,
            'arch': arch, 'scheme': primary}


def step_fit(ctx: Context) -> dict[str, Any]:
    """Навчає остаточну метамодель обраної архітектури на всіх наборах."""
    from ..training.meta import fit_final

    bundle = fit_final(ctx.cfg, ctx.paths, ctx['meta_table'], ctx['arch'],
                       seed=int(ctx.cfg['seed']))
    mp = ctx.paths.models / 'meta_model.joblib'
    ctx.artifact(mp, kind='model', step='fit')
    ctx.log(f'meta-model fitted: {bundle["arch"]}, '
            f'{len(bundle["feature_cols"])} features', step='fit')
    return {'meta_bundle': bundle}


def step_instance(ctx: Context) -> dict[str, Any]:
    """Навчає модель рівня прикладу — бал підозрілості окремої молекули.

    Беруться лише таблиці, що відповідають поточній мета-вибірці: каталог
    артефактів накопичує результати всіх прогонів, і без фільтра за `uid` у
    навчання потрапили б таблиці зі старою стандартизацією та з наборів,
    яких уже немає в конфігурації.
    """
    import pandas as pd

    from ..models.meta.instance import InstanceNoiseModel

    files = sorted((ctx.paths.experiments / 'instances').glob('*.parquet'))
    if not files:
        ctx.log('no instance-level feature tables — step skipped',
                step='instance')
        return {'instance_model': None}

    known = set(ctx['meta_table']['uid'].astype(str))
    files = [f for f in files if f.stem in known]
    if not files:
        ctx.log('no instance table matches the current meta-sample — '
                'step skipped', step='instance')
        return {'instance_model': None}

    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if str(f['noise_type'].iloc[0]) != 'CLEAN']
    if not frames:
        ctx.log('only clean copies among the tables — step skipped',
                step='instance')
        return {'instance_model': None}

    model = InstanceNoiseModel().fit(frames)
    ip = ctx.paths.models / 'instance_model.joblib'
    model.save(ip)
    ctx.artifact(ip, kind='model', step='instance')
    ctx.log(f'instance-level model fitted on {len(frames)} tables',
            step='instance')
    return {'instance_model': str(ip)}


def step_pin(ctx: Context) -> dict[str, Any]:
    """Прив'язує навчену модель до вибірки, на якій її навчено.

    Без цього запису неможливо відповісти на питання, чи входив набір, який
    користувач зараз діагностує, у навчальну вибірку — а від цього залежить,
    чи означає отримана оцінка хоч щось.
    """
    from ..models import registry

    summary = ctx.get('lodo_summary')
    chosen = {}
    if summary is not None and len(summary):
        row = summary[summary['arch'] == ctx['arch']]
        if len(row):
            chosen = {k: (float(v) if isinstance(v, (int, float)) else v)
                      for k, v in row.iloc[0].items()
                      if k in ('mae', 'rmse', 'r2', 'picp', 'type_bacc')
                      and v == v}          # NaN не записуємо

    # Перелік наборів береться з тієї самої таблиці мета-прикладів, на якій
    # модель справді навчено, а не з параметрів прогону чи профілю: запис
    # має відповідати дійсності навіть тоді, коли крок породження пропущено
    # або частина наборів не дала жодного мета-прикладу.
    datasets = sorted({str(d).split('__')[0]
                       for d in ctx['meta_table']['dataset'].unique()})
    shards = sorted(str(d) for d in ctx['meta_table']['dataset'].unique())

    pin = registry.write_pin(
        ctx.paths.models,
        datasets=shards,
        source=str(ctx.params.get('source', 'reference')),
        run_id=ctx.run_id,
        arch=str(ctx['arch']),
        n_meta_examples=int(len(ctx['meta_table'])),
        scheme=str(ctx.get('scheme', '')),
        metrics=chosen)
    ctx.log(f'pinned to {len(pin["datasets"])} datasets '
            f'({", ".join(datasets)})', step='pin')
    return {'pin': pin}


def step_targets(ctx: Context) -> dict[str, Any]:
    """Перевіряє досягнення цільових показників п. 2.1.7."""
    from ..evaluation.metrics import check_targets

    # `check_targets` приймає пласке відображення метрика -> число, а не
    # таблицю: він нічого не знає ні про архітектури, ні про схеми. Рядок
    # обраної архітектури доповнюється показниками класифікатора типу, бо
    # цілі п. 2.1.7 охоплюють обидві задачі мета-рівня.
    summary = ctx['lodo_summary']
    arch = ctx['arch']
    row = summary[summary['arch'] == arch]
    if not len(row):
        ctx.log(f'architecture {arch} is absent from the summary — '
                f'target metrics skipped', step='targets')
        return {'targets': {}}

    best = row.iloc[0].to_dict()
    tclf = summary[summary['arch'] == 'type_clf']
    if len(tclf):
        best.update({k: tclf.iloc[0][k] for k in ('type_bacc', 'type_macro_f1')
                     if k in tclf.columns})
    res = check_targets({k: v for k, v in best.items()
                         if isinstance(v, (int, float)) and v == v})
    tp = ctx.paths.reporting / 'meta_targets.json'
    payload = {'arch': arch, 'scheme': ctx['scheme'], 'targets': res}
    tp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                  encoding='utf-8')
    ctx.artifact(tp, kind='targets', step='targets')
    for name, t in (res or {}).items():
        if isinstance(t, dict) and 'value' in t:
            ctx.bus.emit(Kind.META_METRICS,
                         f'{name}: {t["value"]} (target {t.get("target")}) — '
                         + ('met' if t.get('met') else 'not met'),
                         step='targets', metric=name, **t)
    return {'targets': payload}


# ---------------------------------------------------------------- конвеєр

STEPS = [
    Step(StepSpec('generate', 'Generating meta-examples',
                  'for every base dataset, the full grid of noise type x level x '
                  'repeat: noise is injected, the five base models are trained on '
                  'the scaffold folds, and the nine blocks of behavioural features '
                  'are computed. Combinations already computed come from cache',
                  produces=('datasets', 'per_dataset'),
                  artifacts=('05_model_input/meta_<dataset>.parquet',
                             'experiments/meta_cache/'),
                  group=GROUP_GENERATE), step_generate),
    Step(StepSpec('collect', 'Assembling the training set',
                  'meta-examples from every dataset gathered into one table',
                  requires=('datasets',), produces=('meta_table',),
                  artifacts=('05_model_input/meta_all.parquet',),
                  group=GROUP_GENERATE), step_collect),
    Step(StepSpec('select', 'Architecture selection',
                  'five meta-model architectures compared leave-one-dataset-out: '
                  'each is scored on a dataset it has never seen',
                  requires=('meta_table',),
                  produces=('lodo_metrics', 'lodo_summary', 'arch', 'scheme'),
                  artifacts=('07_reporting/lodo_metrics.csv',), group=GROUP_TRAIN),
         step_select),
    Step(StepSpec('fit', 'Fitting the meta-model',
                  'the final model of the selected architecture, on every meta-example',
                  requires=('meta_table', 'arch'), produces=('meta_bundle',),
                  artifacts=('06_models/meta_model.joblib',), group=GROUP_TRAIN),
         step_fit),
    Step(StepSpec('instance', 'Instance-level model',
                  'a suspicion score for a single molecule, from how the ensemble '
                  'behaved on it',
                  requires=('meta_bundle',), produces=('instance_model',),
                  artifacts=('06_models/instance_model.joblib',),
                  group=GROUP_TRAIN, optional=True), step_instance),
    Step(StepSpec('pin', 'Pinning the model to its training set',
                  'a record of which datasets the model was trained on: without it '
                  'an honest estimate cannot be told apart from an estimate made '
                  'on the model\'s own training data',
                  requires=('meta_bundle', 'arch'), produces=('pin',),
                  artifacts=('06_models/trained_on.json',),
                  group=GROUP_TRAIN), step_pin),
    Step(StepSpec('targets', 'Target metrics check',
                  'the achieved MAE and coverage against the targets of § 2.1.7',
                  requires=('lodo_summary', 'arch', 'scheme'), produces=('targets',),
                  artifacts=('07_reporting/meta_targets.json',), group=GROUP_EVAL),
         step_targets),
]


def build() -> Pipeline:
    return Pipeline(
        'train', 'Training the upper-level models',
        STEPS, inputs=(),
        description='Generates meta-examples by injecting noise of a known level '
                    'and type, trains the upper-level models on them, and checks '
                    'those models on datasets they have never seen.')
