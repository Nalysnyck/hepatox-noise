"""Декларативний опис архітектури: що з чим з'єднано і що передається.

Навіщо окремий модуль. Веб-застосунок має показати схему системи — блоки
моделей нижнього рівня, блоки метарівня і те, **які саме ознаки** йдуть по
кожній стрілці. Якщо цей опис писати у фронтенді, він розійдеться з кодом при
першій же зміні. Тут він один, лежить поряд із моделями й перевіряється
тестами проти справжнього переліку ознак навченої моделі.

Опис **не** виконує обчислень і нічого не імпортує з моделей: це дані про
структуру, доступні до будь-якого прогону, тому схему видно ще до запуску.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------- нижній рівень


@dataclass(frozen=True)
class BaseModelSpec:
    """Модель нижнього рівня: навчається на самих молекулах."""

    id: str
    title: str
    representation: str          # яке представлення молекули отримує на вхід
    family: str                  # сімейство методу — для групування у схемі
    iterative: bool              # чи дає траєкторію навчання (блок динаміки)
    note: str = ''


BASE_MODELS: tuple[BaseModelSpec, ...] = (
    BaseModelSpec('rf', 'Random forest', 'ECFP4 + descriptors', 'tree ensemble',
                  False, 'robust baseline; yields well-calibrated probabilities'),
    BaseModelSpec('xgb', 'XGBoost', 'ECFP4 + descriptors', 'gradient boosting',
                  False, 'more sensitive to individual mislabels than the forest'),
    BaseModelSpec('knn', 'kNN on Tanimoto', 'ECFP4 (bit vectors)', 'metric',
                  False, 'its prediction depends only on the neighbourhood, so it '
                         'measures local label consistency directly'),
    BaseModelSpec('dmpnn', 'D-MPNN', 'molecular graph', 'graph neural network',
                  True, 'message passing along bonds; yields a per-epoch trajectory'),
    BaseModelSpec('chemberta', 'ChemBERTa', 'SMILES tokens', 'transformer',
                  True, 'transfer learning from 77M structures'),
)

MODEL_ORDER: tuple[str, ...] = tuple(m.id for m in BASE_MODELS)

# ------------------------------------------------------------- блоки ознак


@dataclass(frozen=True)
class BlockSpec:
    """Блок поведінкових ознак — одна стрілка від ансамблю до метарівня."""

    id: str
    thesis_block: int            # блок п. 2.3.2 записки, до якого належить група
    title: str
    prefix: str                  # префікс назв ознак у векторі z
    question: str                # на яке питання про розмітку відповідає блок
    per_model: bool              # чи є окремі ознаки для кожної моделі
    needs_iterative: bool = False


FEATURE_BLOCKS: tuple[BlockSpec, ...] = (
    BlockSpec('perf', 1, 'Predictive quality', 'perf_',
              'how predictable the labels are in the first place', True),
    BlockSpec('gap', 1, 'Train-validation gap', 'gap_',
              'whether the models memorise labels instead of learning structure',
              True),
    BlockSpec('dis', 2, 'Model disagreement', 'dis_',
              'whether different representations give different answers', False),
    BlockSpec('agree', 2, 'Agreement with the labels', 'agree_',
              'how often the ensemble votes against the recorded label', False),
    BlockSpec('dyn', 3, 'Learning dynamics', 'dyn_',
              'when an example is learned and whether it is forgotten', True, True),
    BlockSpec('loss', 4, 'Loss distribution', 'loss_',
              'whether a separate group of hard examples sits beside the easy ones',
              False),
    BlockSpec('cal', 5, 'Calibration', 'cal_',
              'whether the model\'s confidence matches how often it is right', True),
    BlockSpec('sp', 6, 'Spatial structure', 'sp_',
              'whether the errors lie close together in chemical space', False),
    BlockSpec('cl', 7, 'Cluster concentration', 'cl_',
              'whether the noise is concentrated in clusters of similar structures',
              False),
    BlockSpec('as', 8, 'Class asymmetry', 'as_',
              'whether the noise is one-sided (0->1 more often than 1->0)', False),
    BlockSpec('ce', 9, 'Confident errors', 'ce_',
              'whether there are examples the ensemble confidently contradicts',
              False),
)

#: Назви дев'яти блоків п. 2.3.2 записки. Груп префіксів одинадцять, бо
#: блоки 1 і 2 записки реалізовані двома групами ознак кожен; нумерація тут
#: іде за запискою, щоб підпис у застосунку не розходився з текстом.
THESIS_BLOCKS: dict[int, str] = {
    1: 'Performance measures and their degradation',
    2: 'Ensemble disagreement',
    3: 'Learning dynamics',
    4: 'Per-example loss distribution',
    5: 'Calibration measures',
    6: 'Spatial consistency features',
    7: 'Cluster-wise loss concentration — signature of structured noise',
    8: 'Class asymmetry of errors — signature of directed noise',
    9: 'Confident errors — signature of instance-dependent noise',
}

BLOCK_BY_PREFIX = {b.prefix: b for b in FEATURE_BLOCKS}

# ------------------------------------------------------------- верхній рівень


@dataclass(frozen=True)
class MetaModelSpec:
    """Модель верхнього рівня: вхід — вектор поведінкових ознак."""

    id: str
    title: str
    task: str                    # що саме оцінює
    output: str                  # у якому вигляді
    note: str = ''
    estimator: str = ''          # повний шлях класу, який фактично навчається
    estimator_note: str = ''     # як саме він налаштований
    wraps: str | None = None     # id моделі, яку обгортає (для конформних)


# Поле `estimator` називає клас, який справді навчається, а не родину методу.
# Назва «Cross-conformal quantile forest» не каже, чия це реалізація, і
# побачити це можна лише в коді; тоді вкладка описує модель, якої користувач
# не може зіставити з бібліотекою. Шлях записано повністю, щоб його можна було
# імпортувати як є, — на це є тест `test_meta_estimators_importable`, інакше
# підпис розійшовся б із реалізацією при першій же її заміні.
META_MODELS: tuple[MetaModelSpec, ...] = (
    MetaModelSpec('lgbm_quantile', 'LightGBM, quantile loss',
                  'noise level ε', 'three quantiles (lower, median, upper)',
                  estimator='lightgbm.LGBMRegressor',
                  estimator_note='objective="quantile" for the bounds, '
                                 'objective="mae" for the point estimate'),
    MetaModelSpec('qrf', 'Quantile random forest',
                  'noise level ε', 'quantiles from the empirical leaf distribution',
                  estimator='quantile_forest.RandomForestQuantileRegressor',
                  estimator_note='quantiles read straight from the leaf '
                                 'distribution, no distributional assumption'),
    MetaModelSpec('mlp_pinball', 'Perceptron, pinball loss',
                  'noise level ε', 'all three quantiles at once',
                  estimator='torch.nn.Sequential',
                  estimator_note='Linear/ReLU stack with three outputs, Adam, '
                                 'pinball loss'),
    MetaModelSpec('cqr', 'Conformalised quantile regression',
                  'noise level ε', 'interval with a coverage guarantee',
                  'calibrated on a held-out split',
                  estimator='lightgbm.LGBMRegressor',
                  estimator_note='the same regressor as lgbm_quantile, plus an '
                                 'additive conformal correction E',
                  wraps='lgbm_quantile'),
    MetaModelSpec('cqrf', 'Cross-conformal quantile forest',
                  'noise level ε', 'interval with a coverage guarantee',
                  'calibrated leave-one-group-out, so it uses every example and '
                  'loses none of them to calibration',
                  estimator='quantile_forest.RandomForestQuantileRegressor',
                  estimator_note='the same forest as qrf, plus a multiplicative '
                                 'conformal correction E on the interval width',
                  wraps='qrf'),
    MetaModelSpec('type_clf', 'Mechanism classifier',
                  'noise type', 'probability over the types (SYM/ASYM/STRUCT/IDN)',
                  estimator='lightgbm.LGBMClassifier',
                  estimator_note='multiclass objective, balanced sample weights'),
    MetaModelSpec('instance', 'Instance-level model',
                  'suspicion of a single molecule', 'score s_i in [0, 1]',
                  'its input is instance-level features, not dataset-level ones',
                  estimator='sklearn.linear_model.LogisticRegression',
                  estimator_note='one per noise type plus a pooled one, '
                                 'class_weight="balanced"'),
)

META_BY_ID = {m.id: m for m in META_MODELS}


# --------------------------------------------------------- розбір назв ознак

_REL = re.compile(r'^(abs|rel)_')


def parse_feature(name: str) -> dict[str, str | None]:
    """Розбирає назву ознаки на складові: нормування, блок, модель.

    `rel_perf_rf_auroc` -> нормування «rel», блок «perf», модель «rf»,
    величина «auroc». Потрібне веб-застосунку: клік на стрілці «модель ->
    метамодель» показує ознаки саме цієї моделі.
    """
    norm = None
    m = _REL.match(name)
    core = name
    if m:
        norm, core = m.group(1), name[m.end():]
    block = next((b for b in FEATURE_BLOCKS
                  if core.startswith(b.prefix)), None)
    rest = core[len(block.prefix):] if block else core
    model = next((mid for mid in MODEL_ORDER if rest.startswith(mid + '_')), None)
    quantity = rest[len(model) + 1:] if model else rest
    return {'name': name, 'norm': norm,
            'block': block.id if block else None,
            'model': model, 'quantity': quantity}


def features_by_model(feature_names: list[str]) -> dict[str, list[str]]:
    """Ознаки, згруповані за моделлю нижнього рівня.

    Ознаки без прив'язки до моделі (розбіжність, просторові, кластерні)
    потрапляють у ключ `'ансамбль'`: вони описують ансамбль як ціле.
    """
    out: dict[str, list[str]] = {m: [] for m in MODEL_ORDER}
    out['ансамбль'] = []
    for n in feature_names:
        p = parse_feature(n)
        out[p['model'] or 'ансамбль'].append(n)
    return {k: v for k, v in out.items() if v}


def features_by_block(feature_names: list[str]) -> dict[str, list[str]]:
    """Ознаки, згруповані за блоком п. 2.3.2."""
    out: dict[str, list[str]] = {}
    for n in feature_names:
        out.setdefault(parse_feature(n)['block'] or 'інше', []).append(n)
    return out


def describe(feature_names: list[str] | None = None) -> dict:
    """Повний опис архітектури для веб-застосунку.

    Якщо передати перелік ознак навченої моделі, стрілки отримають справжні
    ознаки й їхню кількість; без нього повертається лише схема.
    """
    by_model = features_by_model(feature_names or [])
    by_block = features_by_block(feature_names or [])
    return {
        'base_models': [
            {**m.__dict__, 'features': by_model.get(m.id, []),
             'n_features': len(by_model.get(m.id, []))}
            for m in BASE_MODELS],
        'ensemble_features': by_model.get('ансамбль', []),
        'blocks': [
            {**b.__dict__,
             'thesis_title': THESIS_BLOCKS[b.thesis_block],
             'features': by_block.get(b.id, []),
             'n_features': len(by_block.get(b.id, []))}
            for b in FEATURE_BLOCKS],
        'meta_models': [m.__dict__ for m in META_MODELS],
        'n_features': len(feature_names or []),
    }
