"""Класифікатор механізму шуму розмітки (п. 2.3.3).

Відокремлений від регресорів рівня шуму: це інша задача (багатокласова
класифікація проти квантильної регресії) з іншими метриками й іншою цільовою
змінною, хоча й на тому самому векторі поведінкових ознак.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TypeClassifier:
    """Багатокласовий градієнтний бустинг із ваговими коефіцієнтами класів (п. 2.1.7).

    Видає розподіл імовірностей за трьома типами шуму, а не категоричну мітку (п. 2.3.3).
    """

    cfg: object
    seed: int = 0

    def __post_init__(self):
        self.model = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        import lightgbm as lgb
        from sklearn.utils.class_weight import compute_sample_weight

        c = dict(self.cfg.meta['lgbm'])
        self.classes_ = np.unique(y)
        w = compute_sample_weight('balanced', y)
        self.model = lgb.LGBMClassifier(
            objective='multiclass', num_class=len(self.classes_),
            n_estimators=int(c['n_estimators']), learning_rate=float(c['learning_rate']),
            num_leaves=int(c['num_leaves']), min_child_samples=int(c['min_child_samples']),
            subsample=float(c['subsample']), subsample_freq=1,
            colsample_bytree=float(c['colsample_bytree']), reg_lambda=float(c['reg_lambda']),
            random_state=self.seed, n_jobs=1, verbose=-1)
        self.model.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
