"""Meta Layer: навчання та оцінювання метамоделі-оркестратора.

Стратегія оцінювання — leave-one-dataset-out (п. 2.2.4): метамодель навчається на
мета-прикладах, породжених із чотирьох базових наборів, і тестується на п'ятому.
Відбір ознак та стандартизація виконуються лише на навчальній частині кожного
розбиття, тому оцінка не є оптимістично зміщеною.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from ..evaluation import metrics as ev
from ..features import selection as ft
from ..evaluation import schemes as sp
from . import tuning as tn
from ..models.meta import META_REGRESSORS, ConformalizedQuantile, TypeClassifier


def _fit_regressor(name: str, cfg: Cfg, X: np.ndarray, y: np.ndarray,
                   groups: np.ndarray | None, seed: int):
    import inspect

    model = META_REGRESSORS[name](cfg, float(cfg.meta['alpha_lo']),
                                  float(cfg.meta['alpha_hi']), seed)
    # Групи передаються тим моделям, які їх приймають. Перевірка саме за
    # сигнатурою, а не за класом: прив'язка до конкретного класу означала б, що
    # нова конформна архітектура мовчки навчиться без груп — і відкалібрується
    # сама на собі, без жодної помилки й без жодного сліду в результатах.
    if 'groups' in inspect.signature(model.fit).parameters:
        model.fit(X, y, groups=groups)
    else:
        model.fit(X, y)
    return model


def _tuning_cfg(cfg: Cfg) -> dict:
    t = dict(cfg.meta.get('tuning', {}) or {})
    t.setdefault('enabled', False)
    t.setdefault('inner_folds', 4)
    return t


def lodo_evaluate(cfg: Cfg, meta: pd.DataFrame, architectures: list[str] | None = None,
                  max_features: int = 120, seed: int = 0,
                  scheme: str = 'lodo', overlap: pd.DataFrame | None = None,
                  max_overlap: float = 0.25,
                  tuning_log: list[dict] | None = None,
                  on_split: Callable[[int, int, str, pd.DataFrame], bool] | None = None,
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Порівняльне дослідження архітектур метамоделі за заданою схемою перевірки.

    `scheme` — одна з `lodo`, `losfo`, `lodo_oe` (ADR-0004). За `lodo_oe` з
    навчальної частини кожного розбиття вилучаються набори, що перетинаються з
    відкладеним понад `max_overlap`.

    `on_split` — необов'язковий зворотний виклик, що виконується після
    кожного розбиття: `(номер, усього, назва відкладеного, рядки розбиття)`.
    Повертає `False`, щоб припинити обхід. Один прохід усієї сітки триває
    хвилини й не подає ознак життя, тому виклик потрібен тому, хто показує хід
    роботи або мусить дати змогу її скасувати. На результат він не впливає:
    без нього поведінка функції така сама, як була.

    `tuning_log` — необов'язковий список, у який дописуються записи про
    вкладений підбір гіперпараметрів. Саме список, а не поле результату:
    покласти таблицю в `DataFrame.attrs` не можна, бо `pd.concat` порівнює
    `attrs` через `==`, і для таблиць різної форми це збуджує виняток.

    Повертає (таблиця метрик за розбиттями, таблиця прогнозів по кожному мета-прикладу).
    """
    architectures = architectures or list(META_REGRESSORS)
    df = ft.drop_clean(meta)
    cand = ft.candidate_columns(df)
    tgt = ft.targets(df)
    split_list = sp.splits(df, scheme=scheme, overlap=overlap, max_overlap=max_overlap)
    tune = _tuning_cfg(cfg)

    rows: list[dict] = []
    preds: list[pd.DataFrame] = []
    for i_split, split in enumerate(split_list, start=1):
        held = split['name']
        n_before = len(rows)
        te, tr = split['test_mask'], split['train_mask']
        if len(np.unique(tgt['type'][tr])) < 2 or te.sum() == 0:
            if on_split is not None and not on_split(
                    i_split, len(split_list), held, pd.DataFrame()):
                break
            continue
        # Ранг релевантності обчислюється спільно для обох задач мета-рівня
        # (рівень шуму та тип шуму). Роздільний відбір перевірено емпірично і
        # виявився гіршим для обох задач: ознаки, інформативні щодо типу шуму,
        # корисні й для оцінювання рівня, і навпаки, тому спільне ранжування діє
        # як регуляризація на малій мета-вибірці.
        cols = cols_t = ft.select_features(df.loc[tr, cand], max_features=max_features,
                                           eps=tgt['eps'][tr], types=tgt['type'][tr])
        Xtr, Xte = ft.prepare_matrix(df[tr], cols), ft.prepare_matrix(df[te], cols)
        Xtr_t, Xte_t = ft.prepare_matrix(df[tr], cols_t), ft.prepare_matrix(df[te], cols_t)
        ytr, yte = tgt['eps'][tr], tgt['eps'][te]
        gtr = df.loc[tr, 'dataset'].to_numpy()

        for arch in architectures:
            # Вкладений підбір гіперпараметрів: цілком усередині навчальної
            # частини цього розбиття, тому зовнішня оцінка лишається чесною.
            arch_cfg, ov = cfg, {}
            if tune['enabled']:
                ov, tries = tn.tune_regressor(arch, cfg, Xtr, ytr, gtr, seed,
                                              max_folds=int(tune['inner_folds']))
                if tuning_log is not None and not tries.empty:
                    tuning_log.extend(tries.assign(scheme=scheme, held_out=held)
                                      .to_dict('records'))
                arch_cfg = tn.with_overrides(cfg, arch, ov)

            model = _fit_regressor(arch, arch_cfg, Xtr, ytr, gtr, seed)
            lo, mid, hi = model.predict(Xte)
            m = ev.regression_metrics(yte, lo, mid, hi)
            m.update(ev.interval_diagnostics(yte, lo, hi))
            rows.append({'scheme': scheme, 'held_out': held, 'arch': arch,
                         'n_features': len(cols), 'n_train': int(tr.sum()),
                         'tuned': str(ov) if ov else '',
                         'excluded_for_overlap': ';'.join(split['excluded']), **m})
            preds.append(pd.DataFrame({'uid': df.loc[te, 'uid'].values, 'held_out': held,
                                       'arch': arch, 'scheme': scheme,
                                       'dataset': df.loc[te, 'dataset'].values,
                                       'noise_type': tgt['type'][te], 'eps_true': yte,
                                       'eps_lo': lo, 'eps_hat': mid, 'eps_hi': hi}))

        # класифікатор типу шуму на тому самому розбитті
        clf_cfg = cfg
        if tune['enabled']:
            ov_t, tries_t = tn.tune_type_classifier(cfg, Xtr_t, tgt['type'][tr], gtr, seed,
                                                    max_folds=int(tune['inner_folds']))
            if tuning_log is not None and not tries_t.empty:
                tuning_log.extend(tries_t.assign(scheme=scheme, held_out=held)
                                  .to_dict('records'))
            clf_cfg = tn.with_overrides(cfg, 'lgbm_quantile', ov_t)
        clf = TypeClassifier(clf_cfg, seed).fit(Xtr_t, tgt['type'][tr])
        proba = clf.predict_proba(Xte_t)
        pred = clf.predict(Xte_t)
        tm = ev.type_metrics(tgt['type'][te], pred, proba, clf.classes_)
        rows.append({'scheme': scheme, 'held_out': held, 'arch': 'type_clf',
                     'n_features': len(cols_t), 'n_train': int(tr.sum()),
                     'excluded_for_overlap': ';'.join(split['excluded']), **tm})
        pt = pd.DataFrame({'uid': df.loc[te, 'uid'].values, 'held_out': held,
                           'arch': 'type_clf', 'scheme': scheme,
                           'dataset': df.loc[te, 'dataset'].values,
                           'noise_type': tgt['type'][te], 'type_pred': pred})
        for i, c in enumerate(clf.classes_):
            pt[f'p_{c}'] = proba[:, i]
        preds.append(pt)

        if on_split is not None and not on_split(
                i_split, len(split_list), held, pd.DataFrame(rows[n_before:])):
            break

    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize_lodo(metrics: pd.DataFrame) -> pd.DataFrame:
    """Усереднення метрик за розбиттями; вибір архітектури за MAE та покриттям (п. 2.2.2)."""
    num = metrics.select_dtypes(include=[np.number]).columns
    agg = metrics.groupby('arch')[list(num)].mean(numeric_only=True).reset_index()
    if 'picp' in agg:
        agg['picp_dev'] = (agg['picp'] - 0.90).abs()
        agg = agg.sort_values(['mae', 'picp_dev'], na_position='last')
    return agg


def pick_architecture(summary: pd.DataFrame, picp_tol: float = 0.05) -> str:
    """Два критерії (п. 2.2.2): MAE точкової оцінки та відповідність покриття номіналу.

    Якщо жодна архітектура не вкладається в допуск за покриттям, вибір робиться
    **не за найменшим MAE**. Інтервал, що покриває істинне значення у 17 %
    випадків замість 90 %, не просто неточний — він вводить в оману, і мала
    похибка точкової оцінки цього не компенсує. Тому в такому разі архітектури
    впорядковуються за сумою рангів: спершу за відхиленням покриття, потім за MAE.
    """
    s = summary[summary['arch'] != 'type_clf'].copy()
    s = s[s['mae'].notna()]
    if s.empty:
        return 'lgbm_quantile'
    if 'picp_dev' not in s.columns:
        return str(s.sort_values('mae').iloc[0]['arch'])

    ok = s[s['picp_dev'] <= picp_tol]
    if not ok.empty:
        return str(ok.sort_values('mae').iloc[0]['arch'])

    s['rank'] = s['picp_dev'].rank() * 2 + s['mae'].rank()
    return str(s.sort_values('rank').iloc[0]['arch'])


def fit_final(cfg: Cfg, paths: Paths, meta: pd.DataFrame, arch: str,
              max_features: int = 120, seed: int = 0) -> dict:
    """Фінальна метамодель на всіх мета-прикладах + збереження артефактів (п. 2.4.2)."""
    df = ft.drop_clean(meta)
    cand = ft.candidate_columns(df)
    tgt = ft.targets(df)
    cols = cols_t = ft.select_features(df[cand], max_features=max_features,
                                       eps=tgt['eps'], types=tgt['type'])
    X = ft.prepare_matrix(df, cols)
    Xt = ft.prepare_matrix(df, cols_t)
    groups = df['dataset'].to_numpy()

    # Фінальна модель навчається на всіх мета-прикладах, тому «зовнішньої»
    # частини тут немає, і підбір за внутрішнім циклом по всій мета-вибірці
    # оптимістичного зміщення не створює: оцінки якості беруться не звідси, а з
    # `lodo_evaluate`, де підбір виконується окремо в кожному розбитті.
    tune = _tuning_cfg(cfg)
    reg_cfg = clf_cfg = cfg
    tuned: dict = {}
    if tune['enabled']:
        ov, _ = tn.tune_regressor(arch, cfg, X, tgt['eps'], groups, seed,
                                  max_folds=int(tune['inner_folds']))
        ov_t, _ = tn.tune_type_classifier(cfg, Xt, tgt['type'], groups, seed,
                                          max_folds=int(tune['inner_folds']))
        reg_cfg = tn.with_overrides(cfg, arch, ov)
        clf_cfg = tn.with_overrides(cfg, 'lgbm_quantile', ov_t)
        tuned = {'regressor': ov, 'type_clf': ov_t}

    reg = _fit_regressor(arch, reg_cfg, X, tgt['eps'], groups, seed)
    clf = TypeClassifier(clf_cfg, seed).fit(Xt, tgt['type'])

    # Модель етапу 1 двоетапної процедури (п. 2.3.6): навчається на *ненормованих*
    # ознаках, оскільку для реального набору еталонний профіль z₀ ще не обчислено.
    abs_cand = ft.absolute_columns(df)
    acols = acols_t = ft.select_features(df[abs_cand], max_features=max_features,
                                         eps=tgt['eps'], types=tgt['type'])
    stage1 = {'feature_cols': acols,
              'regressor': _fit_regressor(arch, reg_cfg, ft.prepare_matrix(df, acols),
                                          tgt['eps'], groups, seed),
              'type_cols': acols_t,
              'type_clf': TypeClassifier(clf_cfg, seed).fit(ft.prepare_matrix(df, acols_t),
                                                            tgt['type']),
              'classes': list(clf.classes_)}

    bundle = {'arch': arch, 'feature_cols': cols, 'type_cols': cols_t,
              'regressor': reg, 'type_clf': clf, 'tuned': tuned,
              'alpha_lo': float(cfg.meta['alpha_lo']), 'alpha_hi': float(cfg.meta['alpha_hi']),
              'delta': float(cfg.meta['delta']), 'classes': list(clf.classes_),
              'stage1': stage1}
    out = paths.models / 'meta_model.joblib'
    joblib.dump(bundle, out)
    (paths.models / 'meta_model.json').write_text(
        json.dumps({'arch': arch, 'n_features': len(cols), 'feature_cols': cols,
                    'tuned': {k: str(v) for k, v in tuned.items()},
                    'classes': [str(c) for c in clf.classes_],
                    'n_features_type': len(cols_t), 'feature_cols_type': cols_t,
                    'n_features_stage1': len(acols), 'feature_cols_stage1': acols,
                    'n_meta_examples': int(len(df))}, indent=2, ensure_ascii=False),
        encoding='utf-8')
    return bundle


def load_meta_model(paths: Paths) -> dict:
    return joblib.load(paths.models / 'meta_model.joblib')


def predict_meta(bundle: dict, rel_features: dict[str, float]) -> dict:
    """Застосування метамоделі до одного набору: оцінка ε, інтервал та розподіл типів."""
    def _vec(columns: list[str]) -> np.ndarray:
        v = np.array([[float(rel_features.get(c, 0.0)) for c in columns]], dtype=float)
        return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

    lo, mid, hi = bundle['regressor'].predict(_vec(bundle['feature_cols']))
    proba = bundle['type_clf'].predict_proba(
        _vec(bundle.get('type_cols', bundle['feature_cols'])))[0]
    classes = [str(c) for c in bundle['classes']]
    return {'eps_hat': float(mid[0]), 'eps_lo': float(max(lo[0], 0.0)),
            'eps_hi': float(min(hi[0], 0.5)),
            'type_proba': dict(zip(classes, map(float, proba))),
            'type_pred': classes[int(np.argmax(proba))]}
