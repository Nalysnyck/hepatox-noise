"""Каркас конвеєра: перевірка опису, виконання, події.

Головна цінність каркаса — у тому, що неузгоджений конвеєр **не збирається**.
Помилку в описі кроків треба бачити до запуску, а не через півгодини
обчислень, тому більшість тестів тут про конструктор, а не про прогін.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hepatox_noise.core.events import EventBus, Kind, read_jsonl
from hepatox_noise.pipelines.base import (Context, Pipeline, PipelineError, Step,
                                          StepSpec)


def _step(sid, requires=(), produces=(), fn=None, **kw):
    return Step(StepSpec(sid, sid.title(), f'крок {sid}',
                         requires=tuple(requires), produces=tuple(produces), **kw),
                fn or (lambda ctx: {p: p for p in produces}))


@pytest.fixture
def ctx(tmp_path, cfg):
    from hepatox_noise.core import Paths

    bus = EventBus('t1')
    return Context(cfg=cfg, paths=Paths.from_cfg(cfg), bus=bus,
                   run_id='t1', run_dir=tmp_path)


# ------------------------------------------------------------ опис і перевірка

def test_missing_input_is_caught_at_build_time():
    with pytest.raises(PipelineError, match='needs'):
        Pipeline('p', 'П', [_step('b', requires=['a'], produces=['c'])])


def test_declared_input_satisfies_requirement():
    p = Pipeline('p', 'П', [_step('b', requires=['a'], produces=['c'])], inputs=['a'])
    assert [s.id for s in p.steps] == ['b']


def test_earlier_step_satisfies_requirement():
    p = Pipeline('p', 'П', [_step('a', produces=['x']),
                            _step('b', requires=['x'], produces=['y'])])
    assert p.terminal_outputs == ('y',)


def test_duplicate_step_id_is_caught():
    with pytest.raises(PipelineError, match='declared twice'):
        Pipeline('p', 'П', [_step('a', produces=['x']), _step('a', produces=['z'])])


def test_requirement_order_matters():
    """Крок, що просить результат пізнішого кроку, — помилка опису."""
    with pytest.raises(PipelineError):
        Pipeline('p', 'П', [_step('b', requires=['y'], produces=['x']),
                            _step('a', produces=['y'])])


def test_schema_is_json_serialisable():
    import json

    p = Pipeline('p', 'П', [_step('a', produces=['x'], group='Г')])
    json.dumps(p.to_json())            # не має кидати


def test_schema_groups_steps_in_order():
    p = Pipeline('p', 'П', [_step('a', produces=['x'], group='Перша'),
                            _step('b', requires=['x'], produces=['y'], group='Перша'),
                            _step('c', requires=['y'], produces=['z'], group='Друга')])
    groups = p.to_json()['groups']
    assert [g['id'] for g in groups] == ['Перша', 'Друга']
    assert [s['id'] for s in groups[0]['steps']] == ['a', 'b']


# ------------------------------------------------------------------ виконання

def test_run_passes_results_between_steps(ctx):
    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=lambda c: {'x': 41}),
                            _step('b', requires=['x'], produces=['y'],
                                  fn=lambda c: {'y': c['x'] + 1})])
    p.run(ctx)
    assert ctx['y'] == 42


def test_step_that_lies_about_output_fails(ctx):
    """Крок оголосив результат і не повернув його — помилка, а не тиха втрата."""
    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=lambda c: {})])
    with pytest.raises(PipelineError, match='did not return'):
        p.run(ctx)


def test_failing_step_stops_the_run(ctx):
    def boom(c):
        raise ValueError('не вийшло')

    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=boom),
                            _step('b', requires=['x'], produces=['y'])])
    with pytest.raises(PipelineError):
        p.run(ctx)
    assert 'y' not in ctx


def test_optional_step_failure_does_not_stop_the_run(ctx):
    def boom(c):
        raise ValueError('немає кластерів потрібного розміру')

    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=boom, optional=True),
                            _step('b', produces=['y'], fn=lambda c: {'y': 1})])
    p.run(ctx)
    assert ctx['y'] == 1 and 'x' not in ctx


def test_done_step_is_skipped(ctx):
    calls = []
    s = Step(StepSpec('a', 'A', 'опис', produces=('x',)),
             fn=lambda c: calls.append(1) or {'x': 1},
             is_done=lambda c: True)
    Pipeline('p', 'П', [s]).run(ctx)
    assert not calls
    kinds = [e.kind for e in ctx.bus.since()]
    assert Kind.STEP_SKIPPED in kinds


def test_only_runs_the_named_steps(ctx):
    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=lambda c: {'x': 1}),
                            _step('b', requires=['x'], produces=['y'],
                                  fn=lambda c: {'y': 2})])
    p.run(ctx, only=['a'])
    assert 'x' in ctx and 'y' not in ctx


def test_cancellation_stops_before_next_step(ctx):
    def cancel(c):
        c.cancelled = True
        return {'x': 1}

    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=cancel),
                            _step('b', requires=['x'], produces=['y'],
                                  fn=lambda c: {'y': 2})])
    p.run(ctx)
    assert 'y' not in ctx
    assert any(e.kind is Kind.RUN_FAILED for e in ctx.bus.since())


# -------------------------------------------------------------------- події

def test_events_are_numbered_and_replayable(ctx):
    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=lambda c: {'x': 1})])
    p.run(ctx)
    evs = ctx.bus.since()
    assert [e.seq for e in evs] == list(range(1, len(evs) + 1))
    assert ctx.bus.since(evs[-1].seq) == []
    assert len(ctx.bus.since(1)) == len(evs) - 1


def test_broken_subscriber_does_not_break_the_run(ctx):
    """Збій відображення не має зривати обчислення."""
    ctx.bus.subscribe(lambda e: (_ for _ in ()).throw(RuntimeError('екран упав')))
    p = Pipeline('p', 'П', [_step('a', produces=['x'], fn=lambda c: {'x': 1})])
    p.run(ctx)
    assert ctx['x'] == 1


def test_jsonl_log_survives_a_crash(tmp_path, cfg):
    from hepatox_noise.core import Paths
    from hepatox_noise.core.events import jsonl_sink

    log = tmp_path / 'events.jsonl'
    bus = EventBus('t2')
    bus.subscribe(jsonl_sink(log))
    c = Context(cfg=cfg, paths=Paths.from_cfg(cfg), bus=bus, run_id='t2',
                run_dir=tmp_path)

    def boom(ctx):
        raise ValueError('обірвалося')

    with pytest.raises(PipelineError):
        Pipeline('p', 'П', [_step('a', produces=['x'], fn=boom)]).run(c)

    written = read_jsonl(log)
    assert [e['kind'] for e in written][:2] == ['run.started', 'step.started']
    assert any(e['kind'] == 'step.failed' for e in written)
    # обірваний останній рядок не має ламати читання
    log.write_text(log.read_text(encoding='utf-8') + '{"неповний',  encoding='utf-8')
    assert len(read_jsonl(log)) == len(written)


def test_progress_reports_fraction(ctx):
    def work(c):
        c.progress('a', 3, 4, 'три з чотирьох')
        return {'x': 1}

    Pipeline('p', 'П', [_step('a', produces=['x'], fn=work)]).run(ctx)
    pr = [e for e in ctx.bus.since() if e.kind is Kind.STEP_PROGRESS]
    assert pr and pr[0].payload['fraction'] == 0.75


# --------------------------------------------- вибір джерела набору в diagnose


class _Cfg:
    """Мінімум, якого просить крок: атрибут `ensemble` і доступ за ключем."""

    ensemble = {'dmpnn': {'batch_size': 50}}

    def __getitem__(self, key):
        return {'seed': 0}[key]


class _Ctx:
    """Контекст без шини подій: крокові `load_dataset` більшого не треба."""

    def __init__(self, datasets_dir, name):
        self.cfg = _Cfg()
        self.paths = SimpleNamespace(datasets=datasets_dir)
        self.params = {'dataset': name}
        self.state: dict = {}

    def __contains__(self, key):
        return key in self.state

    def __getitem__(self, key):
        return self.state[key]

    def log(self, *_a, **_k):
        return None


def _stub_loaders(monkeypatch):
    """Підміняє обидва завантажувачі й повідомляє, який із них покликали."""
    import pandas as pd

    from hepatox_noise.data import bundle as bundle_mod

    called: dict[str, str] = {}

    def fake_from_frame(_cfg, _name, table):
        called['source'] = 'прийнятий'
        return SimpleNamespace(n=len(table), y=pd.Series([0, 1]),
                               batch_size=0, batch_seed=0)

    def fake_load_bundle(_cfg, _paths, _name):
        called['source'] = 'еталонний'
        return SimpleNamespace(n=1, y=pd.Series([0, 1]),
                               batch_size=0, batch_seed=0)

    monkeypatch.setattr(bundle_mod, 'bundle_from_frame', fake_from_frame)
    monkeypatch.setattr(bundle_mod, 'load_bundle', fake_load_bundle)
    return called


def test_прийнятий_набір_має_перевагу_над_еталонним(tmp_path, monkeypatch):
    """Назву прийнятого набору вибирає людина, і вона може збігтися з еталонною."""
    import pandas as pd

    from hepatox_noise.pipelines import diagnose as dg

    name = 'dilirank'
    pd.DataFrame({'smiles': ['CCO', 'CCN'], 'label': [0, 1]}).to_parquet(
        tmp_path / f'{name}.parquet', index=False)

    called = _stub_loaders(monkeypatch)
    dg.step_load_dataset(_Ctx(tmp_path, name))      # type: ignore[arg-type]
    assert called['source'] == 'прийнятий'


def test_без_прийнятого_береться_еталонний(tmp_path, monkeypatch):
    from hepatox_noise.pipelines import diagnose as dg

    called = _stub_loaders(monkeypatch)
    dg.step_load_dataset(_Ctx(tmp_path, 'dilirank'))  # type: ignore[arg-type]
    assert called['source'] == 'еталонний'
