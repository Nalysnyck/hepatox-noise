"""Інтерпретація метамоделі значеннями Шеплі (SHAP) [24], п. 2.2.2."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _tree_model(regressor):
    """Дістає деревну модель, на якій визначені TreeSHAP."""
    for attr in ('models', 'base'):
        obj = getattr(regressor, attr, None)
        if isinstance(obj, dict) and 'mid' in obj:
            return obj['mid']
        if obj is not None:
            inner = getattr(obj, 'models', None)
            if isinstance(inner, dict) and 'mid' in inner:
                return inner['mid']
    return getattr(regressor, 'model', None)


def shap_values(model, X: np.ndarray, cols: list[str]) -> pd.DataFrame:
    import shap

    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X)
    if isinstance(sv, list):
        sv = np.mean([np.abs(s) for s in sv], axis=0)
    elif sv.ndim == 3:
        sv = np.abs(sv).mean(axis=2)
    return pd.DataFrame(sv, columns=cols)


def _surrogate(model, X: np.ndarray, seed: int = 0):
    """Деревна модель-замісник, навчена відтворювати прогноз метамоделі.

    TreeSHAP визначений лише для деревних моделей певних бібліотек. Якщо обрана
    архітектура метамоделі їх не підтримує (перцептрон із пінбольними виходами,
    квантильні регресійні ліси), інтерпретація все одно потрібна: пояснення
    внеску ознак — вимога п. 2.2.2.

    Тому навчається замісник — градієнтний бустинг, що передбачає **вихід самої
    метамоделі**, а не істинний рівень шуму. Пояснюється саме поведінка
    метамоделі; якість наближення звітується окремо як R² замісника, і при
    низькому R² пояснення не слід трактувати буквально.
    """
    import lightgbm as lgb
    from sklearn.metrics import r2_score

    _, mid, _ = model.predict(X)
    sur = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                            min_child_samples=10, random_state=seed, n_jobs=1,
                            verbose=-1).fit(X, mid)
    return sur, float(r2_score(mid, sur.predict(X)))


def explain_regressor(bundle: dict, X: np.ndarray,
                      allow_surrogate: bool = True) -> pd.DataFrame:
    """Внесок ознак у точкову оцінку рівня шуму."""
    m = _tree_model(bundle['regressor'])
    surrogate_r2 = None
    if m is None or not hasattr(m, 'predict'):
        if not allow_surrogate:
            return pd.DataFrame()
        try:
            m, surrogate_r2 = _surrogate(bundle['regressor'], X)
        except Exception:
            return pd.DataFrame()
    try:
        sv = shap_values(m, X, bundle['feature_cols'])
    except Exception:
        if not allow_surrogate or surrogate_r2 is not None:
            return pd.DataFrame()
        try:
            m, surrogate_r2 = _surrogate(bundle['regressor'], X)
            sv = shap_values(m, X, bundle['feature_cols'])
        except Exception:
            return pd.DataFrame()
    imp = sv.abs().mean().sort_values(ascending=False)
    out = imp.rename('mean_abs_shap').reset_index().rename(columns={'index': 'feature'})
    out['surrogate_r2'] = surrogate_r2        # None, якщо пояснено саму модель
    return out


def explain_type_classifier(bundle: dict, X: np.ndarray) -> pd.DataFrame:
    """Які саме аномалії поведінки ансамблю привели до висновку про тип шуму."""
    clf = bundle['type_clf'].model
    sv = shap_values(clf, X, bundle['feature_cols'])
    imp = sv.abs().mean().sort_values(ascending=False)
    return imp.rename('mean_abs_shap').reset_index().rename(columns={'index': 'feature'})


def local_explanation(bundle: dict, x: np.ndarray, top: int = 10) -> pd.DataFrame:
    """Локальне пояснення однієї діагностики (для звіту користувачеві)."""
    import shap

    m = _tree_model(bundle['regressor'])
    if m is None:
        return pd.DataFrame()
    sv = shap.TreeExplainer(m).shap_values(np.atleast_2d(x))
    sv = np.asarray(sv).reshape(-1)
    df = pd.DataFrame({'feature': bundle['feature_cols'], 'shap': sv,
                       'value': np.atleast_2d(x)[0]})
    return df.reindex(df['shap'].abs().sort_values(ascending=False).index).head(top)
