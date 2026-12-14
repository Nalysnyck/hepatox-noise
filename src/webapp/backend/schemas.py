"""Форми відповідей API — одне місце, де описано, що саме повертає сервер.

Схеми потрібні не для перевірки (дані вже перевірені там, де обчислені), а щоб
фронтенд мав machine-readable опис: із них генерується `/openapi.json`, а з
нього — типи TypeScript. Без цього назви полів існували б у двох місцях
незалежно й розходилися при кожній зміні.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RunStatus = Literal['running', 'ok', 'failed', 'cancelled']


class StepOut(BaseModel):
    id: str
    title: str
    description: str
    requires: list[str] = []
    produces: list[str] = []
    artifacts: list[str] = []
    group: str = ''
    optional: bool = False


class GroupOut(BaseModel):
    id: str
    title: str
    steps: list[StepOut]


class PipelineOut(BaseModel):
    """Схема конвеєра — доступна до запуску, тому вкладку видно одразу."""

    id: str
    title: str
    description: str
    inputs: list[str] = []
    steps: list[StepOut]
    groups: list[GroupOut]
    outputs: list[str] = []


class BaseModelOut(BaseModel):
    id: str
    title: str
    representation: str
    family: str
    iterative: bool
    note: str = ''
    features: list[str] = []
    n_features: int = 0


class BlockOut(BaseModel):
    id: str
    thesis_block: int           # 1-9, нумерація п. 2.3.2 записки
    thesis_title: str
    title: str
    prefix: str
    question: str
    per_model: bool
    needs_iterative: bool = False
    features: list[str] = []
    n_features: int = 0


class MetaModelOut(BaseModel):
    id: str
    title: str
    task: str
    output: str
    note: str = ''
    estimator: str = ''                  # клас, який фактично навчається
    estimator_note: str = ''             # як саме він налаштований
    wraps: str | None = None             # id обгорнутої моделі, якщо є


class TopologyOut(BaseModel):
    """Блоки моделей і те, які ознаки йдуть по кожній стрілці."""

    base_models: list[BaseModelOut]
    ensemble_features: list[str] = []
    blocks: list[BlockOut]
    meta_models: list[MetaModelOut]
    n_features: int = 0
    trained: bool = Field(False, description='чи взято ознаки з навченої моделі')
    arch: str | None = None


class EventOut(BaseModel):
    kind: str
    run_id: str
    step: str | None = None
    message: str = ''
    payload: dict[str, Any] = {}
    ts: float
    seq: int


class RunOut(BaseModel):
    run_id: str
    pipeline: str
    status: RunStatus
    error: str | None = None
    started_at: float
    finished_at: float | None = None
    elapsed_s: float = 0
    last_seq: int = 0
    params: dict[str, Any] = {}


class ValidationOut(BaseModel):
    """Результат перевірки завантаженого файлу без збереження."""

    ok: bool
    errors: list[str] = []
    warnings: list[str] = []
    detected: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    conflicts: list[dict[str, Any]] = []
    preview: list[dict[str, Any]] = []


class PinOut(BaseModel):
    trained_at: str = ''
    datasets: list[str] = []
    source: str = ''
    run_id: str = ''
    arch: str = ''
    n_meta_examples: int = 0
    scheme: str = ''
    metrics: dict = {}


class ModelStateOut(BaseModel):
    trained: bool
    instance_model: bool = False
    pinned: PinOut | None = None
    model: dict = {}
    n_history: int = 0
    reference_datasets: list[str] = []


class DatasetOut(BaseModel):
    role: str = 'test'              # train | test
    pinned: bool = False
    train_overlap: float | None = None            # входить у вибірку навченої моделі
    source_file: str = ''
    name: str
    source: Literal['uploaded', 'reference']
    n: int
    pos_rate: float | None = None
    path: str
    run_id: str | None = None
    warnings: list[str] = []


class PredictionOut(BaseModel):
    eps_hat: float
    eps_lo: float
    eps_hi: float
    type_pred: str
    type_proba: dict[str, float] = {}
    arch: str | None = None


class ResultOut(BaseModel):
    """Підсумок діагностики — вміст вкладки результатів."""

    run_id: str
    dataset: str
    n: int
    prediction: PredictionOut
    converged: bool
    history: list[dict[str, Any]] = []
    audit_summary: dict[str, Any] = {}
    n_clusters_flagged: int = 0
    #: Скільки сполук вилучено як уже бачені в навчанні (крок `drop_training`).
    dedup: dict[str, Any] = {}


class AuditRowOut(BaseModel):
    """Рядок черги на перевірку. Назви полів — ті самі, що в `inference.audit`."""

    cid: str | int
    smiles: str
    label: int
    s_noisy: float = Field(description='бал підозрілості s_i')
    tier: str | None = None
    rank: int | None = None
    reasons: str = ''
    suggested_label: int | None = None
    label_flip: bool | None = None
    cluster: int | None = None
    in_suspicious_cluster: bool | None = None
    cluster_motif: str | None = None
    ens_mean_prob: float | None = None


class ClusterOut(BaseModel):
    """Рядок переліку підозрілих кластерів із `inference.clusters`."""

    cluster: int
    size: int
    s_mean: float | None = None
    p_value: float | None = None
    p_adj: float | None = None
    significant: bool | None = None
    enrichment: float | None = None
    mcs_smarts: str | None = None
    pains_alert: str | None = None
