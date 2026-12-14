"""Ensemble Layer: навчання п'яти базових моделей у режимі перехресної валідації.

Контракт Ensemble -> Feature Extraction (п. 2.4.1):
  * матриця прогнозів out-of-fold P розмірності n x K            -> Parquet
  * тензор траєкторій навчання                                   -> NPZ
  * метрики моделей                                              -> JSON
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Cfg
from ..models.base import ModelOutputs
from ..models.base import ChemBERTaFineTuneModel, ChemBERTaModel
from ..models.base import RandomForestModel, TanimotoKNNModel, XGBoostModel
from ..models.base import DMPNNModel

MODEL_ORDER = ('rf', 'xgb', 'knn', 'dmpnn', 'chemberta')
MODEL_CLASSES = {
    'rf': RandomForestModel,
    'xgb': XGBoostModel,
    'knn': TanimotoKNNModel,
    'dmpnn': DMPNNModel,
    'chemberta': ChemBERTaModel,
}


def model_class(cfg: Cfg, name: str):
    """Клас моделі з урахуванням режимів, перемикних у конфігурації.

    Єдиний такий перемикач — режим трансформера (п. 2.2.1): заморожений
    кодувальник за замовчуванням або донавчання тіла моделі за
    `ensemble.chemberta.finetune`. Вибір зроблено перемикачем, а не незмінним
    рішенням, щоб обидва режими можна було порівняти на тих самих даних
    (`analysis/chemberta_ablation.py`).
    """
    if name == 'chemberta' and bool((cfg.ensemble.get('chemberta') or {}).get('finetune', False)):
        return ChemBERTaFineTuneModel
    return MODEL_CLASSES[name]


@dataclass
class EnsembleRun:
    """Повний результат роботи ансамблю на одній (зашумленій) версії набору."""

    uid: str
    y_obs: np.ndarray
    folds: np.ndarray
    outputs: dict[str, ModelOutputs] = field(default_factory=dict, repr=False)

    @property
    def model_names(self) -> list[str]:
        return [m for m in MODEL_ORDER if m in self.outputs]

    @property
    def oof_matrix(self) -> np.ndarray:
        """(n, K) матриця out-of-fold прогнозів."""
        return np.column_stack([self.outputs[m].oof_prob for m in self.model_names])

    @property
    def train_matrix(self) -> np.ndarray:
        return np.column_stack([self.outputs[m].train_prob_mean for m in self.model_names])


def run_ensemble(cfg: Cfg, bundle, y_obs: np.ndarray, uid: str,
                 models: list[str] | None = None, seed: int = 0,
                 on_event=None) -> EnsembleRun:
    """Навчає всі моделі ансамблю в режимі перехресної валідації.

    `on_event` передається моделям без змін: через нього веб-інтерфейс отримує
    події про початок і завершення навчання кожної моделі та про кожну фолду.
    """
    names = models or list(MODEL_ORDER)
    run = EnsembleRun(uid=uid, y_obs=y_obs, folds=bundle.folds)
    for i, name in enumerate(names):
        if on_event is not None:
            on_event({'kind': 'model_start', 'model': name,
                      'index': i, 'total': len(names)})
        model = model_class(cfg, name)(cfg, seed=seed)
        run.outputs[name] = model.run_cv(bundle, y_obs, on_event=on_event)
        if on_event is not None:
            o = run.outputs[name]
            on_event({'kind': 'model_done', 'model': name, 'index': i,
                      'total': len(names), 'is_iterative': o.is_iterative})
    return run


# ------------------------------------------------------- матеріалізація


def run_dir(artifacts: Path, uid: str) -> Path:
    d = artifacts / 'ensemble' / uid
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_run(artifacts: Path, run: EnsembleRun, table: pd.DataFrame,
             mask: np.ndarray | None = None, metrics: dict | None = None) -> Path:
    d = run_dir(artifacts, run.uid)
    oof = pd.DataFrame(run.oof_matrix, columns=[f'oof_{m}' for m in run.model_names])
    trn = pd.DataFrame(run.train_matrix, columns=[f'trn_{m}' for m in run.model_names])
    out = pd.concat([table[['cid', 'smiles', 'scaffold_fold']].reset_index(drop=True),
                     pd.DataFrame({'label': run.y_obs}), oof, trn], axis=1)
    if mask is not None:
        out['is_noisy'] = mask
    out.to_parquet(d / 'oof.parquet', index=False)

    tens: dict[str, np.ndarray] = {}
    for m, o in run.outputs.items():
        if o.traj is not None:
            tens[f'traj_{m}'] = o.traj.astype(np.float16)
            tens[f'trainmask_{m}'] = o.train_mask
            tens[f'valloss_{m}'] = o.val_loss_curves
    if tens:
        np.savez_compressed(d / 'trajectories.npz', **tens)
    if metrics is not None:
        (d / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                        encoding='utf-8')
    return d


def load_run(artifacts: Path, uid: str) -> tuple[pd.DataFrame, dict]:
    d = run_dir(artifacts, uid)
    oof = pd.read_parquet(d / 'oof.parquet')
    tens = {}
    p = d / 'trajectories.npz'
    if p.exists():
        z = np.load(p)
        tens = {k: z[k] for k in z.files}
    return oof, tens
