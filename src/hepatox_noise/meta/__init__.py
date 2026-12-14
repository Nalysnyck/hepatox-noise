"""Сумісність: вміст пакета переїхав (фаза 4 переструктурування).

    meta.train         -> training.meta
    meta.tuning        -> training.tuning
    meta.evaluate      -> evaluation.metrics
    meta.splits        -> evaluation.schemes
    meta.shap_explain  -> evaluation.explain
    meta.features      -> features.selection
    meta.models        -> models.meta   (лишається тут як shim для pickle)

Пакет існує винятково тому, що навчена метамодель посилається на
`hepatox_noise.meta.models`. Див. докстрок у `models.py`.
"""
