"""Схема конфігурації: перевірка, а не перетворення.

Моделі описують, **які ключі допустимі й у яких межах**. Вони навмисно не
використовуються для побудови робочої конфігурації: `validate_config` перевіряє
словник і повертає його **без змін**.

Чому так. Значення за замовчуванням живуть у коді, біля місця використання
(`cfg.ensemble['chemberta'].get('unfreeze_last', 0)`), і не завжди збігаються з
тим, що стоїть у `default.yaml` (там `unfreeze_last: 4`, у коді — `0`:
«донавчати всі шари»). Якби валідація підставляла власні значення, профіль без
цього ключа змінив би поведінку моделі — мовчки й непомітно. Тому значення в
моделях нижче існують лише для того, щоб відсутній ключ не вважався помилкою.

Перевірка ловить те, що раніше виявлялося як `KeyError` на півгодинному етапі
обчислень або як тихо проігнорована описка в імені ключа.
"""
from __future__ import annotations

import difflib
from typing import Literal, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

NOISE_TYPES = {'SYM', 'ASYM', 'STRUCT', 'IDN'}
CLUSTER_MODES = {'butina', 'butina_adaptive', 'scaffold'}


class _Strict(BaseModel):
    """Невідомий ключ — помилка: описка в імені інакше лишається незамеченою."""

    model_config = ConfigDict(extra='forbid')


# ------------------------------------------------------------------- шляхи

class PathsCfg(_Strict):
    external: str | None = None
    raw: str | None = None
    interim: str | None = None
    primary: str | None = None
    feature: str | None = None
    model_input: str | None = None
    models: str | None = None
    reporting: str | None = None
    experiments: str | None = None
    datasets: str | None = None
    runs: str | None = None
    # старі імена шарів (ADR-0001, розділ «Наслідки»)
    processed: str | None = None
    meta: str | None = None
    reports: str | None = None
    artifacts: str | None = None


# -------------------------------------------------------------------- дані

class EcfpCfg(_Strict):
    radius: int = Field(ge=0, le=6)
    n_bits: int = Field(ge=64, le=16384)


class DescriptorsCfg(_Strict):
    names: list[str] = Field(min_length=1)


class ChemBertaDataCfg(_Strict):
    model: str
    max_len: int = Field(ge=16, le=512)
    batch_size: int = Field(ge=1)


class DataCfg(_Strict):
    base_datasets: list[str] = Field(min_length=1)
    max_n: int = Field(ge=50)
    n_scaffold_folds: int = Field(default=5, ge=2, le=20)
    stratified_scaffold_folds: bool = False
    ecfp: EcfpCfg
    descriptors: DescriptorsCfg
    chemberta: ChemBertaDataCfg


# -------------------------------------------------------------------- шум

class IdnCfg(_Strict):
    tau: float = Field(default=0.15, gt=0)


class AsymCfg(_Strict):
    kappa_choices: list[float] = Field(min_length=1)
    #: Напрямок асиметрії (ADR-0015): `neg_more` — частішим є перехід 0 -> 1,
    #: `pos_more` — перехід 1 -> 0. Схема перевіряє значення, бо помилка в
    #: ньому дала б дзеркальний механізм шуму без жодної ознаки в числах.
    direction: Literal['neg_more', 'pos_more'] = 'neg_more'


class StructCfg(_Strict):
    butina_cutoff: float = Field(gt=0, lt=1)
    in_cluster_rate: float = Field(ge=0, le=1)
    in_cluster_share: float = Field(ge=0, le=1)
    cluster_mode: str = 'butina_adaptive'
    cutoff_ladder: list[float] = Field(default_factory=list)
    target_coverage: float = Field(default=0.6, ge=0, le=1)

    @model_validator(mode='after')
    def _check_mode(self):
        if self.cluster_mode not in CLUSTER_MODES:
            raise ValueError(f'cluster_mode: {self.cluster_mode!r}, '
                             f'one of {sorted(CLUSTER_MODES)} is expected')
        return self


class NoiseCfg(_Strict):
    # Рівень шуму за визначенням лежить у (0; 0.5]: за eps > 0.5 мітки були б
    # неправильними частіше, ніж правильними (meta/models.py, EPS_MAX).
    levels: list[float] = Field(min_length=1)
    types: list[str] = Field(min_length=1)
    repeats: int = Field(ge=1)
    shuffle_grid: bool = False
    idn: IdnCfg = IdnCfg()
    asym: AsymCfg
    struct: StructCfg

    @model_validator(mode='after')
    def _check(self):
        bad = [t for t in self.types if t not in NOISE_TYPES]
        if bad:
            raise ValueError(f'noise.types: unknown mechanisms {bad}, '
                             f'expected from {sorted(NOISE_TYPES)}')
        out = [x for x in self.levels if not 0 < x <= 0.5]
        if out:
            raise ValueError(f'noise.levels: {out} outside (0; 0.5]; a level above 0.5 would mean '
                             'the labels are wrong more often than right')
        return self


# ----------------------------------------------------------------- ансамбль

class RfCfg(_Strict):
    n_estimators: int = Field(ge=1)
    min_samples_leaf: int = Field(ge=1)
    max_features: str | int | float


class XgbCfg(_Strict):
    n_estimators: int = Field(ge=1)
    max_depth: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    reg_lambda: float = Field(ge=0)


class KnnCfg(_Strict):
    k: int = Field(ge=1)


class DmpnnCfg(_Strict):
    hidden: int = Field(ge=1)
    depth: int = Field(ge=1)
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    batch_size: int = Field(ge=1)
    dropout: float = Field(ge=0, lt=1)


class ChemBertaHeadCfg(_Strict):
    hidden: int = Field(ge=1)
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    batch_size: int = Field(ge=1)
    dropout: float = Field(ge=0, lt=1)


class ChemBertaCfg(_Strict):
    finetune: bool = False
    epochs: int = Field(default=6, ge=1)
    lr: float = Field(default=2e-5, gt=0)
    batch_size: int = Field(default=16, ge=1)
    unfreeze_last: int = Field(default=0, ge=0)
    eval_batch_size: int = Field(default=64, ge=1)


class EnsembleCfg(_Strict):
    n_folds: int = Field(ge=2, le=20)
    rf: RfCfg
    xgb: XgbCfg
    knn: KnnCfg
    dmpnn: DmpnnCfg
    chemberta_head: ChemBertaHeadCfg
    chemberta: ChemBertaCfg = ChemBertaCfg()
    calibration_bins: int = Field(ge=2)
    knn_consistency_k: int = Field(ge=1)


# --------------------------------------------------------------- метамодель

class LgbmCfg(_Strict):
    n_estimators: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    num_leaves: int = Field(ge=2)
    min_child_samples: int = Field(ge=1)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    reg_lambda: float = Field(ge=0)


class QrfCfg(_Strict):
    n_estimators: int = Field(ge=1)
    min_samples_leaf: int = Field(ge=1)


class MlpCfg(_Strict):
    hidden: list[int] = Field(min_length=1)
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)


class CqrCfg(_Strict):
    cal_fraction: float = Field(gt=0, lt=1)


class CqrfCfg(_Strict):
    cal_folds: int = Field(default=4, ge=2)


class TuningCfg(_Strict):
    enabled: bool = False
    inner_folds: int = Field(default=4, ge=2)


class MetaCfg(_Strict):
    alpha_lo: float = Field(gt=0, lt=1)
    alpha_hi: float = Field(gt=0, lt=1)
    delta: float = Field(gt=0)
    lgbm: LgbmCfg
    qrf: QrfCfg
    mlp: MlpCfg
    cqr: CqrCfg
    cqrf: CqrfCfg = CqrfCfg()
    tuning: TuningCfg = TuningCfg()

    @model_validator(mode='after')
    def _check(self):
        if self.alpha_lo >= self.alpha_hi:
            raise ValueError(f'meta.alpha_lo ({self.alpha_lo}) must be smaller than '
                             f'alpha_hi ({self.alpha_hi})')
        return self


# -------------------------------------------------------------- діагностика

class TwoStageCfg(_Strict):
    max_iter: int = Field(ge=1)
    tol: float = Field(gt=0)
    damping: float = Field(default=0.5, gt=0, le=1)


class DiagnoseCfg(_Strict):
    struct_threshold: float = Field(ge=0, le=1)
    permutations: int = Field(ge=1)
    fdr_q: float = Field(gt=0, lt=1)
    two_stage: TwoStageCfg


class ConformalCfg(_Strict):
    alpha: float = Field(gt=0, lt=1)


# ------------------------------------------------------------------- корінь

class AppConfig(_Strict):
    seed: int
    paths: PathsCfg = PathsCfg()
    data: DataCfg
    noise: NoiseCfg
    ensemble: EnsembleCfg
    meta: MetaCfg
    diagnose: DiagnoseCfg
    conformal: ConformalCfg


class ConfigError(ValueError):
    """Помилка конфігурації з прив'язкою до файлу і ключа."""


def _suggest(key: str, options: list[str]) -> str:
    near = difflib.get_close_matches(key, options, n=1, cutoff=0.6)
    return f' — можливо, «{near[0]}»?' if near else ''


def _allowed_keys(path: tuple[Any, ...]) -> list[str]:
    """Допустимі ключі на даному рівні — для підказки «можливо, ...»."""
    model: Any = AppConfig
    for part in path[:-1]:
        if not isinstance(part, str):
            return []
        field = getattr(model, 'model_fields', {}).get(part)
        if field is None:
            return []
        ann = field.annotation
        model = ann if isinstance(ann, type) and issubclass(ann, BaseModel) else None
        if model is None:
            return []
    return list(getattr(model, 'model_fields', {}))


def validate_config(data: dict, source: str) -> dict:
    """Перевіряє конфігурацію і повертає її **без змін**.

    Жодне значення за замовчуванням із моделей у результат не потрапляє:
    замовчування лишаються в коді, біля місця використання (див. докстрок
    модуля).
    """
    try:
        AppConfig.model_validate(data)
    except ValidationError as e:
        lines = []
        for err in e.errors():
            loc = '.'.join(str(p) for p in err['loc'])
            # pydantic додає технічний префікс до повідомлень валідаторів;
            # для користувача він лише шум.
            msg = err['msg'].removeprefix('Value error, ')
            if err['type'] == 'extra_forbidden':
                key = str(err['loc'][-1])
                msg = f'невідомий ключ{_suggest(key, _allowed_keys(err["loc"]))}'
            elif err['type'] == 'missing':
                msg = 'обов’язковий ключ відсутній'
            lines.append(f'  {loc or "(корінь)"}: {msg}')
        raise ConfigError(
            f'configuration error in {source}:\n' + '\n'.join(lines)) from None
    return data
