"""Конвеєр перевірки: якість навченої моделі на наборах, яких вона не бачила.

Відрізняється від діагностики тим, що тут справжній рівень шуму **відомий**:
мета-приклади породжено керованим внесенням шуму заданого рівня й типу. Тому
тут можна виміряти похибку оцінки, а не лише отримати саму оцінку.

Схема перевірки — «виключити один набір» (п. 2.4.3): модель оцінюють на
наборі, жоден приклад якого не входив у її навчання. Без цього виключення
метрики завищені, і завищені непомітно: модель упізнає набір за його
характерним профілем, а не оцінює шум.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.events import Kind
from .base import Context, Pipeline, Step, StepSpec

GROUP_DATA = 'Evaluation data'
GROUP_EVAL = 'Scoring'


def step_load_table(ctx: Context) -> dict[str, Any]:
    """Читає таблицю мета-прикладів останнього навчання."""
    import pandas as pd

    path = ctx.paths.model_input / 'meta_all.parquet'
    if not path.exists():
        raise FileNotFoundError(
            f'no meta-example table ({path.name}): training must run first, '
            f'otherwise there is nothing to evaluate')
    df = pd.read_parquet(path)
    ctx.log(f'meta-examples: {len(df)} from {df["dataset"].nunique()} datasets',
            step='load_table')
    return {'meta_table': df}


def step_check_model(ctx: Context) -> dict[str, Any]:
    """Переконується, що модель навчена, і читає, на чому саме."""
    from ..models import registry

    st = registry.state(ctx.paths.models)
    if not st['trained']:
        raise FileNotFoundError('no trained model: train first')
    pin = st['pinned'] or {}
    if pin.get('datasets'):
        ctx.log(f'trained on {len(pin["datasets"])} datasets '
                f'({pin.get("source", "?")})', step='check_model')
    else:
        ctx.log('a model exists but carries no training record: the evaluation runs, '
                'but its overlap with training is not established',
                step='check_model')
    return {'model_state': st}


def step_evaluate(ctx: Context) -> dict[str, Any]:
    """Оцінює архітектури за схемою «виключити один набір».

    Розбиття виконуються по одному, а не одним викликом `lodo_evaluate` на всю
    сітку. Причина практична: один прохід триває хвилини, і поки він іде,
    прогін не подає жодної події — в інтерфейсі це не відрізнити від
    зависання. Крім того, скасування перевіряється між кроками, а коли вся
    робота є одним кроком, скасувати її неможливо.

    Тому тут цикл по розбиттях: після кожного йде подія з результатом і
    перевірка `ctx.cancelled`. Зупинка лишається на межі розбиття — обривати
    навчання моделі посеред не можна, — але межа тепер настає за десятки
    секунд, а не за десятки хвилин.

    Типово перевіряється лише архітектура навченої моделі. Решта кандидатів
    належить до порівняння архітектур, яке вже виконано в дослідженні; її
    повторення множить час перевірки на пʼять без нової відповіді.
    """
    from ..evaluation import schemes as sp
    from ..training.meta import lodo_evaluate, summarize_lodo

    df = ctx['meta_table']
    trained_arch = (ctx['model_state'].get('model') or {}).get('arch')

    archs = list(ctx.params.get('architectures') or ())
    if not archs:
        archs = [trained_arch] if trained_arch else []
    if not archs:
        from ..models.meta import META_REGRESSORS
        archs = list(META_REGRESSORS)

    scheme = str(ctx.params.get('scheme') or 'lodo_oe')
    # Матриця перетину мусить покривати саме ті набори, що беруть участь у
    # розбиттях. Кеш у 02_interim може лишитися від іншого складу даних, і
    # тоді правило виключення не виключає нічого: схема називається lodo_oe,
    # а поводиться як lodo, і показники виходять кращими, ніж є насправді.
    # Саме цю різницю ADR-0006 і вимірював.
    ds = sorted(set(df['dataset'].astype(str)))
    overlap = sp.load_overlap(ctx.paths, ds, cfg=ctx.cfg) \
        if scheme == 'lodo_oe' else None
    n_splits = len(sp.splits(df, scheme=scheme, overlap=overlap))
    ctx.log(f'scheme {scheme}: {n_splits} splits, architectures: '
            f'{", ".join(archs)}', step='evaluate')

    def after_split(i: int, total: int, held: str, rows: Any) -> bool:
        for _, r in rows.iterrows():
            ctx.bus.emit(
                Kind.META_METRICS,
                f'{held} / {r["arch"]}: MAE {r["mae"]:.4f}'
                if r.get('mae') == r.get('mae')
                else f'{held} / {r["arch"]}: type classification',
                step='evaluate', arch=str(r['arch']), dataset=str(held),
                mae=_num(r.get('mae')), r2=_num(r.get('r2')),
                picp=_num(r.get('picp')), mpiw=_num(r.get('mpiw')),
                type_bacc=_num(r.get('type_bacc')), scheme=scheme)
        ctx.progress('evaluate', i, total, f'held out {held}')
        if ctx.cancelled:
            ctx.log(f'cancelled after {i} of {total} splits', step='evaluate')
            return False
        return True

    metrics, preds = lodo_evaluate(ctx.cfg, df, architectures=archs,
                                   scheme=scheme, overlap=overlap,
                                   on_split=after_split)
    if ctx.cancelled:
        raise RuntimeError('evaluation cancelled on request; partial '
                           'results were not written')
    if not len(metrics):
        raise RuntimeError(f'scheme {scheme} produced no usable split: there is nothing '
                           f'to evaluate')

    primary = scheme
    summary = summarize_lodo(metrics)

    trained_arch = (ctx['model_state'].get('model') or {}).get('arch')
    for _, r in summary.iterrows():
        ctx.bus.emit(
            Kind.META_METRICS,
            f'{r["arch"]}: MAE {r["mae"]:.4f}' if r['mae'] == r['mae']
            else f'{r["arch"]}: type classification',
            step='evaluate', arch=str(r['arch']),
            mae=_num(r.get('mae')), rmse=_num(r.get('rmse')),
            r2=_num(r.get('r2')), picp=_num(r.get('picp')),
            mpiw=_num(r.get('mpiw')), type_bacc=_num(r.get('type_bacc')),
            type_acc=_num(r.get('type_acc')),
            scheme=primary, chosen=bool(r['arch'] == trained_arch))

    mp = ctx.paths.reporting / 'evaluation_last.csv'
    summary.to_csv(mp, index=False)
    ctx.artifact(mp, kind='metrics', step='evaluate')

    # Самі прогнози, а не лише їхні зведення. Без них неможливо показати ні
    # матрицю плутанини типів шуму, ні оцінку з інтервалом для кожного набору:
    # з усередненого MAE жодне з цих двох не відновлюється.
    pp = ctx.paths.reporting / 'evaluation_predictions.parquet'
    preds.to_parquet(pp, index=False)
    ctx.artifact(pp, kind='predictions', step='evaluate')
    return {'summary': summary, 'scheme': primary, 'all_metrics': metrics}


def step_targets(ctx: Context) -> dict[str, Any]:
    """Порівнює досягнуте з цільовими показниками п. 2.1.7."""
    from ..evaluation.metrics import check_targets

    arch = (ctx['model_state'].get('model') or {}).get('arch')
    summary = ctx['summary']
    if not arch or arch not in set(summary['arch']):
        ctx.log('the trained model\'s architecture is absent from the summary — '
                'target metrics skipped', step='targets')
        return {'targets': {}}

    row = summary[summary['arch'] == arch]
    best = row.iloc[0].to_dict()
    tclf = summary[summary['arch'] == 'type_clf']
    if len(tclf):
        best.update({k: tclf.iloc[0][k] for k in ('type_bacc', 'type_macro_f1')
                     if k in tclf.columns})
    res = check_targets({k: v for k, v in best.items()
                         if isinstance(v, (int, float)) and v == v})
    payload = {'arch': arch, 'scheme': ctx['scheme'], 'targets': res}
    tp = ctx.paths.reporting / 'evaluation_targets.json'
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


def _num(v: Any) -> float | None:
    """NaN у JSON неприпустимий, а порожнє поле читається однозначно."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


# ---------------------------------------------------------------- конвеєр

STEPS = [
    Step(StepSpec('load_table', 'Meta-example table',
                  'meta-examples from the last training, each with a known '
                  'injected noise level and type',
                  produces=('meta_table',), group=GROUP_DATA), step_load_table),
    Step(StepSpec('check_model', 'Trained-state check',
                  'whether a model exists and whether its training set is known',
                  produces=('model_state',), group=GROUP_DATA), step_check_model),
    Step(StepSpec('evaluate', 'Scoring on held-out datasets',
                  'leave-one-dataset-out: every estimate comes from a dataset '
                  'none of whose examples entered training',
                  requires=('meta_table', 'model_state'),
                  produces=('summary', 'scheme', 'all_metrics'),
                  artifacts=('07_reporting/evaluation_last.csv',
                             '07_reporting/evaluation_predictions.parquet'),
                  group=GROUP_EVAL), step_evaluate),
    Step(StepSpec('targets', 'Target metrics',
                  'the achieved MAE and coverage against the targets of § 2.1.7',
                  requires=('summary', 'scheme', 'model_state'),
                  produces=('targets',),
                  artifacts=('07_reporting/evaluation_targets.json',),
                  group=GROUP_EVAL), step_targets),
]


def build() -> Pipeline:
    return Pipeline(
        'evaluate', 'Testing the model on held-out data',
        STEPS, inputs=(),
        description='Measures the error of the estimate where the true noise level '
                    'is known: on meta-examples with deliberately injected noise, '
                    'leave-one-dataset-out.')
