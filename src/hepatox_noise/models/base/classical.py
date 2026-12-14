"""Класичні моделі ансамблю: Random Forest, XGBoost, kNN з метрикою Танімото (п. 2.2.1)."""
from __future__ import annotations

import numpy as np

from .interface import BaseModel, FoldResult


def _features(bundle) -> np.ndarray:
    """ECFP4 + фізико-хімічні дескриптори (вхід для RF та XGBoost)."""
    return np.hstack([bundle.ecfp.astype(np.float32), bundle.desc])


class RandomForestModel(BaseModel):
    """Опорна шумостійка модель: усереднення слабко корельованих дерев."""

    name = 'rf'
    is_iterative = False

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        from sklearn.ensemble import RandomForestClassifier

        X = _features(bundle)
        c = self.cfg.ensemble['rf']
        m = RandomForestClassifier(n_estimators=int(c['n_estimators']),
                                   min_samples_leaf=int(c['min_samples_leaf']),
                                   max_features=c['max_features'],
                                   n_jobs=1, random_state=self.seed)
        m.fit(X[train_idx], y[train_idx])
        return FoldResult(val_idx=val_idx, val_prob=m.predict_proba(X[val_idx])[:, 1],
                          train_idx=train_idx, train_prob=m.predict_proba(X[train_idx])[:, 1])


class XGBoostModel(BaseModel):
    """Модель, чутлива до запам'ятовування помилкових міток."""

    name = 'xgb'
    is_iterative = False

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        from xgboost import XGBClassifier

        X = _features(bundle)
        c = self.cfg.ensemble['xgb']
        m = XGBClassifier(n_estimators=int(c['n_estimators']), max_depth=int(c['max_depth']),
                          learning_rate=float(c['learning_rate']), subsample=float(c['subsample']),
                          colsample_bytree=float(c['colsample_bytree']),
                          reg_lambda=float(c['reg_lambda']), n_jobs=1,
                          tree_method='hist', eval_metric='logloss',
                          random_state=self.seed, verbosity=0)
        m.fit(X[train_idx], y[train_idx])
        return FoldResult(val_idx=val_idx, val_prob=m.predict_proba(X[val_idx])[:, 1],
                          train_idx=train_idx, train_prob=m.predict_proba(X[train_idx])[:, 1])


class TanimotoKNNModel(BaseModel):
    """Зонд локальної узгодженості розмітки: суто локальний непараметричний метод.

    Прогноз = середня мітка k структурно найподібніших сполук навчальної частини,
    зважена подібністю Танімото на ECFP4.
    """

    name = 'knn'
    is_iterative = False

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        S = bundle.sim_matrix
        k = int(self.cfg.ensemble['knn']['k'])

        def predict(query_idx: np.ndarray, pool_idx: np.ndarray, drop_self: bool) -> np.ndarray:
            sub = S[np.ix_(query_idx, pool_idx)].copy()
            if drop_self:
                same = query_idx[:, None] == pool_idx[None, :]
                sub[same] = -1.0
            kk = min(k, sub.shape[1])
            nn = np.argpartition(-sub, kk - 1, axis=1)[:, :kk]
            sims = np.take_along_axis(sub, nn, axis=1)
            labs = y[pool_idx][nn]
            w = np.clip(sims, 1e-6, None)
            return (w * labs).sum(1) / w.sum(1)

        return FoldResult(val_idx=val_idx, val_prob=predict(val_idx, train_idx, False),
                          train_idx=train_idx,
                          train_prob=predict(train_idx, train_idx, True))
