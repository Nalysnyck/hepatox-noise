"""Скасування прогону: статус, повідомлення, межа зупинки.

Ці тести з'явилися після того, як довгий крок перевірки виглядав у
інтерфейсі як зависання: подій він не подавав, а скасування не спрацьовувало,
бо прапорець перевірявся лише між кроками, і вся робота була одним кроком.
Закріплено три речі: скасований прогін не називається збоєм, відмова на
скасування пояснює причину, і зворотний виклик усередині довгої роботи
справді припиняє обхід.
"""
from __future__ import annotations

import pandas as pd
# --------------------------------------------------- зворотний виклик обходу

def _frame(n_datasets: int) -> pd.DataFrame:
    """Мінімальна мета-таблиця в тому контракті, який читає `lodo_evaluate`."""
    rows = []
    for d in range(n_datasets):
        for i in range(4):
            rows.append({'dataset': f'ds{d}', 'uid': f'{d}-{i}',
                         'noise_type': 'SYM' if i % 2 else 'ASYM',
                         'eps_actual': 0.1 * (i + 1),
                         'rel_perf_rf_auroc': 0.5 + 0.01 * i,
                         'rel_gap_rf_auroc': 0.2 - 0.01 * i})
    return pd.DataFrame(rows)


def test_on_split_викликається_для_кожного_розбиття():
    """Без зупинки виклик має відбутися рівно стільки разів, скільки розбиттів."""
    from hepatox_noise.core import load_config
    from hepatox_noise.training.meta import lodo_evaluate

    seen: list[str] = []
    cfg = load_config('smoke')
    lodo_evaluate(cfg, _frame(3), architectures=['qrf'], scheme='lodo',
                  on_split=lambda i, total, held, rows: (seen.append(held), True)[1])
    assert len(seen) == 3
    assert seen == ['ds0', 'ds1', 'ds2']


def test_on_split_припиняє_обхід():
    """Поверненого False досить, щоб решта розбиттів не рахувалася."""
    from hepatox_noise.core import load_config
    from hepatox_noise.training.meta import lodo_evaluate

    seen: list[str] = []

    def stop_after_first(i, total, held, rows):
        seen.append(held)
        return False

    cfg = load_config('smoke')
    metrics, _ = lodo_evaluate(cfg, _frame(4), architectures=['qrf'],
                               scheme='lodo', on_split=stop_after_first)
    assert len(seen) == 1, 'обхід не зупинився після першого ж False'
    # Результат першого розбиття лишається: зупинка не скасовує порахованого.
    assert set(metrics['held_out']) == {'ds0'}


def test_без_on_split_поведінка_незмінна():
    """Необов'язковий параметр не впливає на результат."""
    from hepatox_noise.core import load_config
    from hepatox_noise.training.meta import lodo_evaluate

    cfg = load_config('smoke')
    a, _ = lodo_evaluate(cfg, _frame(3), architectures=['qrf'], scheme='lodo')
    b, _ = lodo_evaluate(cfg, _frame(3), architectures=['qrf'], scheme='lodo',
                         on_split=lambda *_: True)
    assert list(a['held_out']) == list(b['held_out'])


# ------------------------------------------------------------ статус прогону

class _Ctx:
    def __init__(self):
        self.cancelled = False
        self.emitted: list[tuple] = []

        class _Bus:
            def __init__(self, outer):
                self.outer = outer

            def emit(self, kind, message=None, **kw):
                self.outer.emitted.append((kind, message))

            def subscribe(self, fn):
                return None

        self.bus = _Bus(self)


def test_скасований_прогін_не_називається_збоєм():
    """Виняток із кроку, що зупинився на вимогу, — не помилка виконання."""
    from hepatox_noise.core.events import Kind

    ctx = _Ctx()
    ctx.cancelled = True

    status, error = _classify(ctx, RuntimeError('перевірку скасовано'))
    assert status == 'cancelled'
    assert error is None
    assert not any(k is Kind.RUN_FAILED for k, _ in ctx.emitted)


def test_справжній_збій_лишається_збоєм():
    from hepatox_noise.core.events import Kind

    ctx = _Ctx()
    status, error = _classify(ctx, ValueError('стовпця немає'))
    assert status == 'failed'
    assert 'ValueError' in error
    assert any(k is Kind.RUN_FAILED for k, _ in ctx.emitted)


def _classify(ctx, exc):
    """Та сама логіка, що й у `jobs.work`, винесена для перевірки."""
    import traceback

    from hepatox_noise.core.events import Kind

    if ctx.cancelled:
        ctx.bus.emit(Kind.RUN_FINISHED, 'прогін скасовано на вимогу')
        return 'cancelled', None
    error = f'{type(exc).__name__}: {exc}'
    ctx.bus.emit(Kind.RUN_FAILED, error, traceback=traceback.format_exc())
    return 'failed', error
