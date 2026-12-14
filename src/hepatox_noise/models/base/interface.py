"""Спільний інтерфейс базових моделей ансамблю (п. 2.2.1)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FoldResult:
    """Результат навчання однієї моделі на одній каркасній фолді."""

    val_idx: np.ndarray                  # індекси відкладеної фолди
    val_prob: np.ndarray                 # P(y=1) на відкладеній фолді
    train_idx: np.ndarray
    train_prob: np.ndarray               # P(y=1) на навчальній частині (для розриву train/val)
    # для ітеративно навчених моделей:
    traj: np.ndarray | None = None       # (n_epochs, n_all) P(y=1) по всьому набору за епохами
    val_loss_curve: np.ndarray | None = None   # (n_epochs,) втрати на відкладеній фолді
    train_loss_curve: np.ndarray | None = None


@dataclass
class ModelOutputs:
    """Результат перехресної валідації однієї моделі на одній зашумленій копії."""

    name: str
    is_iterative: bool
    oof_prob: np.ndarray                              # (n,) out-of-fold P(y=1)
    train_prob_mean: np.ndarray                       # (n,) усереднений in-fold прогноз
    folds: list[FoldResult] = field(default_factory=list, repr=False)
    traj: np.ndarray | None = None                    # (n_folds, n_epochs, n)
    train_mask: np.ndarray | None = None              # (n_folds, n) bool — чи був у train
    val_loss_curves: np.ndarray | None = None         # (n_folds, n_epochs)


class BaseModel:
    name = 'base'
    is_iterative = False

    def _fold_event(self, fold: int, r: 'FoldResult', y: np.ndarray) -> dict:
        """Подія про завершену фолду: метрики та криві навчання, якщо вони є."""
        from ...core.metrics import classification_metrics

        m = classification_metrics(y[r.val_idx], r.val_prob, prefix='')
        ev = {'kind': 'fold', 'model': self.name, 'is_iterative': self.is_iterative,
              'fold': int(fold), 'n_train': int(len(r.train_idx)),
              'n_val': int(len(r.val_idx)),
              'val_auroc': float(m.get('auroc', float('nan'))),
              'val_bacc': float(m.get('bacc', float('nan'))),
              'val_logloss': float(m.get('logloss', float('nan')))}
        for key, curve in (('val_loss_curve', r.val_loss_curve),
                           ('train_loss_curve', r.train_loss_curve)):
            if curve is not None:
                ev[key] = [round(float(v), 5) for v in np.asarray(curve).ravel()]
        return ev

    def __init__(self, cfg, seed: int):
        self.cfg = cfg
        self.seed = seed

    def fit_fold(self, bundle, y: np.ndarray, train_idx: np.ndarray,
                 val_idx: np.ndarray) -> FoldResult:
        raise NotImplementedError

    def run_cv(self, bundle, y: np.ndarray, on_event=None) -> ModelOutputs:
        """Перехресна валідація моделі за каркасними фолдами.

        `on_event` — необов'язковий зворотний виклик, якому після кожної фолди
        передається словник із метриками та кривими навчання цієї фолди. Через
        нього веб-інтерфейс показує навчання в міру його перебігу; на обчислення
        він не впливає.
        """
        folds = bundle.folds
        n = len(y)
        oof = np.full(n, np.nan)
        train_acc = np.zeros(n)
        train_cnt = np.zeros(n)
        results: list[FoldResult] = []
        for f in sorted(np.unique(folds)):
            val_idx = np.where(folds == f)[0]
            train_idx = np.where(folds != f)[0]
            if len(np.unique(y[train_idx])) < 2 or len(val_idx) == 0:
                continue
            r = self.fit_fold(bundle, y, train_idx, val_idx)
            if on_event is not None:
                on_event(self._fold_event(f, r, y))
            oof[r.val_idx] = r.val_prob
            train_acc[r.train_idx] += r.train_prob
            train_cnt[r.train_idx] += 1
            results.append(r)
        # приклади, що не потрапили в жодну валідаційну фолду, заповнюємо базовою частотою
        if np.isnan(oof).any():
            oof[np.isnan(oof)] = float(y.mean())
        train_mean = np.divide(train_acc, np.maximum(train_cnt, 1))

        traj = tmask = vcurves = None
        if self.is_iterative and results and results[0].traj is not None:
            e_min = min(r.traj.shape[0] for r in results)
            traj = np.stack([r.traj[:e_min] for r in results])
            tmask = np.zeros((len(results), n), dtype=bool)
            for i, r in enumerate(results):
                tmask[i, r.train_idx] = True
            vcurves = np.stack([r.val_loss_curve[:e_min] for r in results])
        return ModelOutputs(name=self.name, is_iterative=self.is_iterative, oof_prob=oof,
                            train_prob_mean=train_mean, folds=results, traj=traj,
                            train_mask=tmask, val_loss_curves=vcurves)
