"""Сумісність: моделі метарівня переїхали в `hepatox_noise.models.meta`.

**Модуль обов'язковий і видаляти його не можна без перенавчання метамоделі.**
`data/06_models/meta_model.joblib` зберігає класи за шляхом «модуль + ім'я»:

    regressor:         hepatox_noise.meta.models.CrossConformalForest
    type_clf:          hepatox_noise.meta.models.TypeClassifier
    stage1.regressor:  hepatox_noise.meta.models.CrossConformalForest
    stage1.type_clf:   hepatox_noise.meta.models.TypeClassifier

Якщо цей шлях перестане віддавати ті самі імена, навчена модель (18 МБ,
півгодинний прогін) стане незавантажуваною. Перевіряється тестом
`src/tests/integration/test_legacy_model_loads.py`.

Новий код імпортує з `hepatox_noise.models.meta`.
"""
from __future__ import annotations

from ..models.meta.regressors import (EPS_MAX, EPS_MIN, META_REGRESSORS,
                                      ConformalizedQuantile, CrossConformalForest,
                                      LGBMQuantile, MetaRegressor, PinballMLP,
                                      QuantileForest, pinball_loss, sort_triple)
from ..models.meta.type_classifier import TypeClassifier

__all__ = ['EPS_MAX', 'EPS_MIN', 'META_REGRESSORS', 'ConformalizedQuantile',
           'CrossConformalForest', 'LGBMQuantile', 'MetaRegressor', 'PinballMLP',
           'QuantileForest', 'TypeClassifier', 'pinball_loss', 'sort_triple']
