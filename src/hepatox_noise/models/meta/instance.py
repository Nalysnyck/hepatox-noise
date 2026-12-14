"""Алгоритм оцінювання зашумленості окремої мітки (п. 2.3.4).

Двокомпонентний підхід: (1) довірче оцінювання [31] за прогнозами ансамблю,
отриманими в режимі перехресної валідації; (2) композитний поведінковий показник
за ознаками рівня прикладу. Компоненти об'єднуються логістичною моделлю, вагові
коефіцієнти якої навчаються *окремо для кожного типу шуму* — за структурованого
шуму вага локальної узгодженості змінює знак порівняно з симетричним випадком.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Ознаки рівня прикладу, визначені в п. 2.3.2: агреговані по ітеративних моделях
# (mean_*), ознаки розбіжності ансамблю, втрат та просторової узгодженості.
BEHAVIOURAL_COLS = ('mean_aum', 'mean_forgetting', 'mean_confidence', 'mean_variability',
                    'mean_correctness',
                    'ens_var', 'ens_vote_split', 'local_agreement', 'loss_ens', 'abs_resid',
                    'nn_sim_top')

# Розширення набору ознаками динаміки *окремо для кожної* ітеративно навченої
# моделі та прогнозами кожної моделі ансамблю (префікси 'dmpnn_', 'chemberta_',
# 'oof_') перевірено емпірично: AUROC за схемою leave-one-dataset-out знизився з
# 0,734 до 0,723, тобто агреговані по моделях ознаки вже містять цей сигнал, а
# окремі додають колінеарність, що погіршує перенесення на новий набір даних.
BEHAVIOURAL_PREFIXES: tuple[str, ...] = ()


# ----------------------------------------------------- компонента 1: довірче оцінювання

def confident_learning_scores(y: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, dict]:
    """Довірче оцінювання [31] на усередненому прогнозі ансамблю.

    Для кожного класу обчислюється типовий (середній) рівень впевненості ансамблю
    серед прикладів, позначених цим класом; приклад є кандидатом на помилкову мітку,
    якщо прогноз впевнено вказує на протилежний клас із перевищенням цього порога.
    Повертає (неперервний показник перевищення порога, пороги за класами).
    """
    y = np.asarray(y, dtype=int)
    P = np.column_stack([1.0 - np.asarray(p1, dtype=float), np.asarray(p1, dtype=float)])
    thr = np.zeros(2)
    for k in (0, 1):
        m = y == k
        thr[k] = float(P[m, k].mean()) if m.any() else 0.5
    other = 1 - y
    # перевищення прогнозу для протилежного класу над його типовим порогом
    margin = P[np.arange(len(y)), other] - thr[other]
    is_candidate = margin > 0
    return margin, {'thresholds': thr.tolist(), 'n_candidates': int(is_candidate.sum()),
                    'candidate_rate': float(is_candidate.mean())}


# -------------------------------------------- компонента 2: поведінковий показник

def behavioural_matrix(inst: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in BEHAVIOURAL_COLS if c in inst.columns]
    cols += sorted(c for c in inst.columns
                   if c.startswith(BEHAVIOURAL_PREFIXES) and c not in cols
                   and pd.api.types.is_numeric_dtype(inst[c]))
    X = inst[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    return X, cols


def build_instance_features(inst: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Матриця ознак рівня прикладу: довірча компонента + поведінкові ознаки."""
    y = inst['label'].to_numpy(dtype=int)
    p_ens = inst['ens_mean_prob'].to_numpy(dtype=float)
    cl, _ = confident_learning_scores(y, p_ens)
    Xb, cols = behavioural_matrix(inst)
    # «самоузгодженість» мітки з прогнозом (знакова відстань)
    signed = np.where(y == 1, p_ens - 0.5, 0.5 - p_ens)
    X = np.column_stack([cl, signed, Xb])
    return X, ['cl_margin', 'signed_conf'] + cols


# ----------------------------------------------- об'єднання логістичною моделлю

class InstanceNoiseModel:
    """Логістична модель p(мітка помилкова) з окремими вагами для кожного типу шуму."""

    def __init__(self):
        self.models: dict[str, object] = {}
        self.cols: list[str] = []
        self.scalers: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, frames: list[pd.DataFrame]) -> 'InstanceNoiseModel':
        from sklearn.linear_model import LogisticRegression

        buckets: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for inst in frames:
            if 'is_noisy' not in inst.columns:
                continue
            t = str(inst['noise_type'].iloc[0])
            if t == 'CLEAN':
                continue
            X, cols = build_instance_features(inst)
            self.cols = cols
            buckets.setdefault(t, []).append((X, inst['is_noisy'].to_numpy(dtype=int)))
            buckets.setdefault('ALL', []).append((X, inst['is_noisy'].to_numpy(dtype=int)))
        for t, parts in buckets.items():
            X = np.vstack([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            if len(np.unique(y)) < 2:
                continue
            mu, sd = X.mean(0), X.std(0) + 1e-9
            Xs = (X - mu) / sd
            lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)
            lr.fit(Xs, y)
            self.models[t] = lr
            self.scalers[t] = (mu, sd)
        return self

    def predict(self, inst: pd.DataFrame, type_proba: dict[str, float] | None = None,
                noise_type: str | None = None) -> np.ndarray:
        """s_i — ймовірність того, що мітка помилкова.

        Якщо передано розподіл імовірностей типів шуму, ваги моделей змішуються
        пропорційно цьому розподілу (п. 2.3.3: типи шуму можуть співіснувати).
        """
        X, _ = build_instance_features(inst)

        def apply(t: str) -> np.ndarray:
            mu, sd = self.scalers[t]
            return self.models[t].predict_proba((X - mu) / sd)[:, 1]

        if noise_type and noise_type in self.models:
            return apply(noise_type)
        if type_proba:
            keys = [t for t in type_proba if t in self.models]
            if keys:
                w = np.array([type_proba[t] for t in keys], dtype=float)
                w = w / max(w.sum(), 1e-9)
                return sum(wi * apply(t) for wi, t in zip(w, keys))
        return apply('ALL')

    def coefficients(self) -> pd.DataFrame:
        """Таблиця ваг за типами шуму — демонструє зміну знака локальної узгодженості."""
        rows = []
        for t, m in self.models.items():
            for c, v in zip(self.cols, np.asarray(m.coef_).ravel()):
                rows.append({'noise_type': t, 'feature': c, 'coef': float(v)})
        return pd.DataFrame(rows)

    def save(self, path: Path) -> None:
        joblib.dump({'models': self.models, 'scalers': self.scalers, 'cols': self.cols}, path)

    @staticmethod
    def load(path: Path) -> 'InstanceNoiseModel':
        d = joblib.load(path)
        m = InstanceNoiseModel()
        m.models, m.scalers, m.cols = d['models'], d['scalers'], d['cols']
        return m


def evaluate_instance_model(model: InstanceNoiseModel, frames: list[pd.DataFrame]) -> pd.DataFrame:
    """AUROC діагностики рівня прикладу за типами та рівнями шуму (п. 2.1.7)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for inst in frames:
        if 'is_noisy' not in inst.columns:
            continue
        t = str(inst['noise_type'].iloc[0])
        if t == 'CLEAN':
            continue
        y = inst['is_noisy'].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        s = model.predict(inst, noise_type=t)
        rows.append({'uid': str(inst['uid'].iloc[0]), 'dataset': str(inst['dataset'].iloc[0]),
                     'noise_type': t, 'eps': float(inst['eps_actual'].iloc[0]),
                     'instance_auroc': float(roc_auc_score(y, s)),
                     'instance_auprc': float(average_precision_score(y, s)),
                     'noise_rate': float(y.mean())})
    return pd.DataFrame(rows)
