"""Інтерфейс командного рядка: пакетний режим роботи системи (п. 2.2.3).

Етапи (кожен матеріалізує свій вихід на диск, п. 2.4.1):
  prepare    — Data Layer: стандартизовані таблиці та молекулярні представлення
  generate   — Noise + Ensemble + Features: таблиця мета-прикладів
  train-meta — Meta Layer: порівняння архітектур (LODO) та фінальна метамодель
  instance   — модель зашумленості окремої мітки + її оцінювання
  diagnose   — діагностика реального набору (двоетапна процедура)
  conformal  — експеримент із шумостійким конформним калібруванням
  verify     — верифікація генератора шуму
  external   — контрольні сценарії зовнішньої валідності
  report     — зведений звіт по всіх етапах
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .core import ConfigError, Paths, env_versions, load_config, set_seed


def _p(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------- prepare

def cmd_prepare(args) -> None:
    from .data.bundle import dataset_meta, load_bundle

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    rows = []
    for d in (args.datasets or cfg.data['base_datasets']):
        b = load_bundle(cfg, paths, d, with_graphs=False)
        rows.append(dataset_meta(d, b.table))
        _p(f'[{d}] n={b.n} ecfp={b.ecfp.shape} desc={b.desc.shape} emb={b.emb.shape}')
    df = pd.DataFrame(rows)
    df.to_csv(paths.reporting / 'datasets.csv', index=False)
    _p(df.to_string(index=False))


# ------------------------------------------------------------------ generate

def cmd_generate(args) -> None:
    from .training.meta_dataset import collect_meta_table, generate_for_dataset

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    datasets = args.datasets or cfg.data['base_datasets']
    for d in datasets:
        out = paths.model_input / f'meta_{d}.parquet'
        if out.exists() and not args.force:
            _p(f'[{d}] вже є {out.name}, пропускаю (--force щоб перезаписати)')
            continue
        generate_for_dataset(cfg, paths, d, limit=args.limit)
    if args.collect:
        df = collect_meta_table(paths, list(cfg.data['base_datasets']))
        _p(f'мета-таблиця: {df.shape}')


def cmd_harvest(args) -> None:
    """Складає мета-таблиці з поштучного кешу, не чекаючи завершення сітки."""
    from .training.meta_dataset import collect_from_cache, collect_meta_table

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    got = []
    for d in (args.datasets or cfg.data['base_datasets']):
        if collect_from_cache(cfg, paths, d) is not None:
            got.append(d)
    if not got:
        _p('нічого не зібрано')
        return
    df = collect_meta_table(paths, got)
    _p(f'мета-таблиця: {df.shape}, наборів {len(got)}')
    _p(df.groupby(['dataset', 'noise_type']).size().unstack(fill_value=0).to_string())


# ---------------------------------------------------------------- train-meta

def cmd_train_meta(args) -> None:
    from .evaluation import explain as sx
    from .features import selection as ft
    from .evaluation import schemes as spm
    from .training.meta import fit_final, lodo_evaluate, pick_architecture, summarize_lodo
    from .evaluation.metrics import check_targets, compare_architectures

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    _p(f'мета-приклади: {meta.shape}')

    datasets = sorted(meta['dataset'].unique())
    overlap = spm.load_overlap(paths, datasets, recompute=True, cfg=cfg)
    overlap.to_csv(paths.reporting / 'overlap_matrix.csv')
    _p('\n=== Перетин базових наборів за структурою (частка меншого) ===')
    _p((overlap * 100).round(1).to_string())

    # Усі схеми перевірки звітуються разом: різниця між ними і є кількісною
    # мірою того, наскільки протікання завищувало результат (ADR-0004).
    schemes = args.schemes or list(spm.SCHEMES)
    all_metrics, all_preds, split_desc = [], [], []
    tuning_log: list[dict] = []
    for scheme in schemes:
        sp = spm.splits(ft.drop_clean(meta), scheme=scheme, overlap=overlap)
        if not sp:
            _p(f'[{scheme}] жодного припустимого розбиття — пропускаю')
            continue
        d = spm.describe(sp, ft.drop_clean(meta))
        d.insert(0, 'scheme', scheme)
        split_desc.append(d)
        m, pr = lodo_evaluate(cfg, meta, max_features=args.max_features,
                              seed=int(cfg['seed']), scheme=scheme, overlap=overlap,
                              tuning_log=tuning_log)
        if m.empty:
            continue
        all_metrics.append(m)
        all_preds.append(pr)
        _p(f'\n=== Схема {scheme}: порівняння архітектур ===')
        sm = summarize_lodo(m)
        show = [c for c in ('arch', 'mae', 'r2', 'picp', 'mpiw', 'type_bacc',
                            'type_macro_f1', 'n_features') if c in sm.columns]
        _p(sm[show].to_string(index=False))

    if not all_metrics:
        _p('жодна схема не дала результатів')
        return
    metrics = pd.concat(all_metrics, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    if split_desc:
        pd.concat(split_desc, ignore_index=True).to_csv(
            paths.reporting / 'split_composition.csv', index=False)
    metrics.to_csv(paths.reporting / 'lodo_metrics.csv', index=False)
    preds.to_parquet(paths.reporting / 'lodo_predictions.parquet', index=False)
    if tuning_log:
        pd.DataFrame(tuning_log).to_csv(paths.reporting / 'tuning_log.csv', index=False)
        _p(f'вкладений підбір: {len(tuning_log)} спроб записано в tuning_log.csv')

    # Основна схема для вибору архітектури та звітування — найсуворіша з
    # доступних: lodo_oe, якщо вона дала розбиття, інакше losfo, інакше lodo.
    primary = next((s for s in ('lodo_oe', 'losfo', 'lodo')
                    if s in set(metrics['scheme'])), schemes[0])
    _p(f'\nосновна схема звітування: {primary}')
    summary = summarize_lodo(metrics[metrics['scheme'] == primary])
    summary.to_csv(paths.reporting / 'lodo_summary.csv', index=False)
    summarize_lodo(metrics).assign(scheme='усі').to_csv(
        paths.reporting / 'lodo_summary_all_schemes.csv', index=False)

    # довірчі інтервали основних метрик із ресемплінгом наборів
    pm = preds[(preds['scheme'] == primary) & preds['eps_hat'].notna()]
    if len(pm):
        ci_rows = []
        for arch, g in pm.groupby('arch'):
            if arch == 'type_clf':
                continue
            err = (g['eps_hat'] - g['eps_true']).abs().to_numpy()
            v, lo, hi = spm.grouped_bootstrap_ci(err, g['dataset'].to_numpy(),
                                                 seed=int(cfg['seed']))
            ci_rows.append({'arch': arch, 'metric': 'mae', 'value': v,
                            'ci_lo': lo, 'ci_hi': hi})
        pd.DataFrame(ci_rows).to_csv(paths.reporting / 'metric_ci.csv', index=False)
        cov = spm.conditional_coverage(pm[pm['arch'] != 'type_clf'])
        if len(cov):
            cov.to_csv(paths.reporting / 'conditional_coverage.csv', index=False)
            _p('\n=== Умовне покриття інтервалу за рівнем шуму ===')
            _p(cov.round(4).to_string(index=False))

    cmp_ = compare_architectures(metrics)
    if len(cmp_):
        cmp_.to_csv(paths.reporting / 'arch_comparison.csv', index=False)
        _p('\n=== Попарне порівняння архітектур (Вілкоксон за розбиттями, '
           'поправка Голма) ===')
        _p(cmp_.round(4).to_string(index=False))
        n_sig = int(cmp_['significant'].sum())
        _p(f'  значущих відмінностей після поправки: {n_sig} з {len(cmp_)}')

    arch = pick_architecture(summary)
    _p(f'\nобрана архітектура: {arch}')
    bundle = fit_final(cfg, paths, meta, arch, max_features=args.max_features,
                       seed=int(cfg['seed']))

    best = summary[summary['arch'] == arch].iloc[0].to_dict()
    tclf = summary[summary['arch'] == 'type_clf']
    if len(tclf):
        best.update({k: tclf.iloc[0][k] for k in ('type_bacc', 'type_macro_f1')
                     if k in tclf.columns})
    targets = check_targets({k: v for k, v in best.items() if isinstance(v, (int, float))})
    (paths.reporting / 'meta_targets.json').write_text(
        json.dumps({'arch': arch, 'targets': targets}, indent=2, ensure_ascii=False),
        encoding='utf-8')
    _p('\n=== Відповідність цільовим значенням (п. 2.1.7) ===')
    for k, v in targets.items():
        _p(f'  {k:16s} {v["value"]:<8} ціль {v["op"]} {v["target"]} -> '
           f'{"ДОСЯГНУТО" if v["met"] else "не досягнуто"}')

    # SHAP-інтерпретація (п. 2.2.2)
    df = ft.drop_clean(meta)
    X = ft.prepare_matrix(df, bundle['feature_cols'])
    try:
        imp = sx.explain_regressor(bundle, X)
        imp.to_csv(paths.reporting / 'shap_eps_importance.csv', index=False)
        impt = sx.explain_type_classifier(bundle, X)
        impt.to_csv(paths.reporting / 'shap_type_importance.csv', index=False)
        _p('\n=== Топ-10 ознак для оцінки рівня шуму (SHAP) ===')
        _p(imp.head(10).to_string(index=False))
        _p('\n=== Топ-10 ознак для класифікації типу шуму (SHAP) ===')
        _p(impt.head(10).to_string(index=False))
    except Exception as e:                                     # noqa: BLE001
        _p(f'SHAP недоступний: {e}')


# ------------------------------------------------------------------ instance

def cmd_instance(args) -> None:
    from .models.meta.instance import InstanceNoiseModel, evaluate_instance_model
    from .evaluation import schemes as spm

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    files = sorted((paths.experiments / 'instances').glob('*.parquet'))
    if not files:
        _p('немає таблиць ознак рівня прикладу — спершу виконайте generate')
        return

    # Беруться лише таблиці, що відповідають ПОТОЧНІЙ мета-вибірці. Каталог
    # артефактів накопичує результати всіх прогонів, і без цього фільтра в
    # навчання потрапили б таблиці зі старою стандартизацією, з наборів, яких
    # уже немає в конфігурації, і без доданих згодом ознак рівня прикладу.
    mp = paths.model_input / 'meta_all.parquet'
    if mp.exists():
        known = set(pd.read_parquet(mp, columns=['uid'])['uid'].astype(str))
        kept = [f for f in files if f.stem in known]
        if len(kept) < len(files):
            _p(f'пропущено {len(files) - len(kept)} таблиць від попередніх прогонів')
        files = kept
    if not files:
        _p('жодна таблиця не відповідає поточній мета-вибірці')
        return

    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if str(f['noise_type'].iloc[0]) != 'CLEAN']
    _p(f'таблиць рівня прикладу: {len(frames)}')

    # Розбиття — ті самі схеми, що й для метамоделі (ADR-0004). Раніше тут була
    # лише вихідна lodo, тому AUROC рівня прикладу був єдиним показником на
    # вкладці огляду, виміряним за протоколом із перетином: він виглядав краще
    # за решту не тому, що модель краща, а тому, що протокол м'якший.
    ds_of = np.array([str(f['dataset'].iloc[0]) for f in frames])
    overlap = spm.load_overlap(paths, sorted(set(ds_of)), cfg=cfg)
    rows = []
    for scheme in spm.SCHEMES:
        sp = spm.splits(pd.DataFrame({'dataset': ds_of}), scheme=scheme,
                        overlap=overlap)
        for s in sp:
            tr = [f for f, m in zip(frames, s['train_mask']) if m]
            te = [f for f, m in zip(frames, s['test_mask']) if m]
            if not tr or not te:
                continue
            m = InstanceNoiseModel().fit(tr)
            ev = evaluate_instance_model(m, te)
            ev['held_out'] = s['name']
            ev['scheme'] = scheme
            ev['excluded_for_overlap'] = ', '.join(s['excluded'])
            rows.append(ev)
    ev = pd.concat(rows, ignore_index=True)
    ev.to_csv(paths.reporting / 'instance_auroc.csv', index=False)

    model = InstanceNoiseModel().fit(frames)
    model.save(paths.models / 'instance_model.joblib')
    model.coefficients().to_csv(paths.reporting / 'instance_coefficients.csv', index=False)

    primary = next((s for s in ('lodo_oe', 'losfo', 'lodo')
                    if s in set(ev['scheme'])), 'lodo')
    _p(f'\n=== AUROC діагностики рівня прикладу (схема {primary}) ===')
    ep = ev[ev['scheme'] == primary]
    by_type = ep.groupby('noise_type')['instance_auroc'].agg(['mean', 'std', 'count'])
    _p(by_type.to_string())
    _p('\nза схемами при eps ~ 0.20 (ціль >= 0.80):')
    for scheme, g in ev.groupby('scheme'):
        n = g[(g['eps'] >= 0.15) & (g['eps'] <= 0.25)]
        if len(n):
            _p(f'  {scheme:8s} AUROC = {n["instance_auroc"].mean():.4f}  (n={len(n)})')
    near = ep[(ep['eps'] >= 0.15) & (ep['eps'] <= 0.25)]
    _p('\n=== Ваги логістичної моделі: локальна узгодженість за типами шуму ===')
    c = model.coefficients()
    _p(c[c['feature'] == 'local_agreement'].to_string(index=False))


# ------------------------------------------------------------------ diagnose

def cmd_diagnose(args) -> None:
    from .data.bundle import bundle_from_frame, load_bundle
    from .inference.diagnose import diagnose_dataset
    from .inference.clusters import suspicious_clusters
    from .models.meta.instance import InstanceNoiseModel
    from .training.meta import load_meta_model

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))
    meta_bundle = load_meta_model(paths)
    ip = paths.models / 'instance_model.joblib'
    inst_model = InstanceNoiseModel.load(ip) if ip.exists() else None

    if args.csv:
        df = pd.read_csv(args.csv)
        cols = {c.lower(): c for c in df.columns}
        smi = cols.get('smiles') or list(df.columns)[0]
        lab = cols.get('label') or list(df.columns)[1]
        tab = pd.DataFrame({'smiles': df[smi].astype(str), 'label': df[lab].astype(int)})
        tab['name'] = df[cols.get('name', smi)].astype(str)
        bundle = bundle_from_frame(cfg, Path(args.csv).stem, tab)
    else:
        bundle = load_bundle(cfg, paths, args.dataset)
        bundle.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])

    res = diagnose_dataset(cfg, bundle, meta_bundle, inst_model)
    pred = res['prediction']
    out = paths.reporting / f'diagnosis_{bundle.name}'
    out.mkdir(parents=True, exist_ok=True)
    res['instance'].assign(smiles=bundle.smiles).to_parquet(out / 'instances.parquet', index=False)
    res['history'].to_csv(out / 'history.csv', index=False)

    _p(f'\n=== Діагностика набору {bundle.name} (n={bundle.n}) ===')
    _p(f'  рівень шуму ε̂ = {pred["eps_hat"]:.4f} '
       f'[{pred["eps_lo"]:.4f}; {pred["eps_hi"]:.4f}] (90% ДІ)')
    _p('  розподіл типів шуму: ' +
       ', '.join(f'{k}={v:.3f}' for k, v in sorted(pred['type_proba'].items(),
                                                   key=lambda t: -t[1])))

    clusters_tab = pd.DataFrame()
    p_struct = pred['type_proba'].get('STRUCT', 0.0)
    if p_struct >= float(cfg['diagnose']['struct_threshold']):
        _p(f'\n  p(STRUCT)={p_struct:.3f} >= порога — запускаю локалізацію (п. 2.3.5)')
        cl = bundle.clusters(cfg.noise['struct']['cluster_mode'],
                             float(cfg.noise['struct']['butina_cutoff']),
                             list(cfg.noise['struct'].get('cutoff_ladder', [])) or None,
                             float(cfg.noise['struct'].get('target_coverage', 0.6)))
        clusters_tab = suspicious_clusters(
            bundle.smiles, res['instance']['s_noisy'].to_numpy(), cl,
            n_perm=int(cfg['diagnose']['permutations']),
            q=float(cfg['diagnose']['fdr_q']), seed=int(cfg['seed']))
        clusters_tab.to_csv(out / 'suspicious_clusters.csv', index=False)
        sig = clusters_tab[clusters_tab['significant']] if len(clusters_tab) else clusters_tab
        _p(f'  значущих кластерів: {len(sig)} з {len(clusters_tab)}')
        if len(sig):
            _p(sig[['cluster', 'size', 's_mean', 'p_adj', 'enrichment',
                    'pains_alert']].head(10).to_string(index=False))
    else:
        _p(f'\n  p(STRUCT)={p_struct:.3f} < порога — локалізація не запускається')
        # прибрати застарілий перелік кластерів від попереднього прогону, інакше
        # він потрапить у зведений звіт і суперечитиме поточній діагностиці
        stale = out / 'suspicious_clusters.csv'
        if stale.exists():
            stale.unlink()
            _p('  (видалено застарілий перелік кластерів від попереднього прогону)')

    # ---- аудит розмітки: ранжований перелік для куратора (diagnose/audit.py)
    from .inference.audit import audit_summary, build_audit, save_audit

    cl_all = None
    if p_struct >= float(cfg['diagnose']['struct_threshold']):
        cl_all = cl
    audit = build_audit(res['instance'], bundle.smiles, pred['eps_hat'], inst_model,
                        clusters=cl_all, clusters_tab=clusters_tab if len(clusters_tab) else None)
    asum = audit_summary(audit, pred['eps_hat'])
    save_audit(out, audit, asum)
    _p(f'\n  аудит: {asum["n_high"]} сполук високого пріоритету, '
       f'{asum["n_medium"]} середнього'
       + (f'; зміну мітки запропоновано для {asum.get("n_flip_suggested_high", 0)} з них'
          if 'n_flip_suggested_high' in asum else ''))
    _p('  найпідозріліші:')
    for _, r in audit.head(5).iterrows():
        _p(f'    {r["rank"]:>4}. s={r["s_noisy"]:.3f} мітка={r["label"]} '
           f'{str(r.get("cid", "")):>16}  {r["reasons"][:90]}')

    (out / 'summary.json').write_text(json.dumps(
        {'dataset': bundle.name, 'n': bundle.n, **pred,
         'n_suspicious_clusters': int(clusters_tab['significant'].sum()) if len(clusters_tab) else 0,
         'converged': bool(res['converged']), 'audit': asum,
         'history': res['history'].to_dict(orient='records')},
        indent=2, ensure_ascii=False), encoding='utf-8')
    if not res['converged']:
        _p('  УВАГА: двоетапна процедура не збіглася за критерієм |Δε̂| < '
           f'{cfg["diagnose"]["two_stage"]["tol"]} за {cfg["diagnose"]["two_stage"]["max_iter"]} '
           'ітерацій — оцінку слід трактувати як орієнтовну')
    _p(f'\n  артефакти: {out}')


# ----------------------------------------------------------------- conformal

def cmd_conformal(args) -> None:
    from .evaluation.conformal.experiment import run_comparison, sensitivity_analysis
    from .training.ensemble import load_run
    from .features import selection as ft
    from .training.meta import load_meta_model

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    df = ft.drop_clean(meta)
    bundle = load_meta_model(paths)
    cols = bundle['feature_cols']

    # Прогнози метамоделі для кожного мета-приклада беруться з
    # lodo_predictions.parquet (режим leave-one-out, щоб не було навчання на
    # тому самому наборі). Таблиця містить прогнози всіх схем перевірки
    # (ADR-0004), тому на один uid припадає кілька рядків — беремо найсуворішу
    # доступну схему і стискаємо до одного рядка на uid.
    t, scheme = _lodo_predictions(paths, bundle['arch'])
    pred_tab = None
    if t is not None and len(t):
        if scheme:
            _p(f'оцінки ε̂ взято зі схеми {scheme}')
        pred_tab = (t.dropna(subset=['eps_hat'])
                    .groupby('uid')[['eps_hat', 'eps_lo', 'eps_hi']].first())
    if pred_tab is None:
        X = ft.prepare_matrix(df, cols)
        lo, mid, hi = bundle['regressor'].predict(X)
        pred_tab = pd.DataFrame({'eps_hat': mid, 'eps_lo': lo, 'eps_hi': hi},
                                index=df['uid'].values)

    uids = [u for u in df['uid'] if u in pred_tab.index]
    if args.limit:
        rng = np.random.default_rng(int(cfg['seed']))
        uids = list(rng.choice(uids, size=min(args.limit, len(uids)), replace=False))

    comp, sens = [], []
    for u in uids:
        try:
            oof, _ = load_run(paths.experiments, u)
        except FileNotFoundError:
            continue
        ip = paths.experiments / 'instances' / f'{u}.parquet'
        if not ip.exists():
            continue
        inst = pd.read_parquet(ip)
        row = df[df['uid'] == u].iloc[0]
        p1 = oof[[c for c in oof.columns if c.startswith('oof_')]].mean(axis=1).to_numpy()
        y_obs = oof['label'].to_numpy(dtype=int)
        y_true = inst['label_true'].to_numpy(dtype=int)
        folds = oof['scaffold_fold'].to_numpy(dtype=int)
        pr = pred_tab.loc[u]
        kind = str(row['noise_type'])
        kappa = float(row['kappa']) if np.isfinite(row.get('kappa', np.nan)) else 1.0
        c = run_comparison(p1, y_obs, y_true, folds, float(row['eps_actual']),
                           float(pr['eps_hat']), float(pr['eps_lo']), float(pr['eps_hi']),
                           alpha=float(cfg['conformal']['alpha']), kind=kind, kappa=kappa,
                           seed=int(cfg['seed']))
        c['uid'] = u
        c['dataset'] = row['dataset']
        c['noise_type'] = kind
        comp.append(c)
        if len(sens) < args.sensitivity:
            s = sensitivity_analysis(p1, y_obs, y_true, folds, float(pr['eps_lo']),
                                     float(pr['eps_hi']), alpha=float(cfg['conformal']['alpha']),
                                     kind=kind, kappa=kappa, seed=int(cfg['seed']))
            s['uid'] = u
            sens.append(s)
    if not comp:
        _p('немає артефактів ансамблю для експерименту')
        return
    C = pd.concat(comp, ignore_index=True)
    C.to_parquet(paths.reporting / 'conformal_comparison.parquet', index=False)
    if sens:
        pd.concat(sens, ignore_index=True).to_csv(paths.reporting / 'conformal_sensitivity.csv',
                                                  index=False)
    agg = (C.groupby('name')[['coverage_true', 'coverage_obs', 'coverage_gap',
                              'avg_set_size', 'empty_rate']]
           .agg(['mean', 'std']).round(4))
    agg.to_csv(paths.reporting / 'conformal_summary.csv')
    _p(f'\n=== Шумостійке конформне калібрування (α={cfg["conformal"]["alpha"]}, '
       f'{len(uids)} мета-прикладів) ===')
    _p(C.groupby('name')[['coverage_true', 'coverage_gap', 'avg_set_size']]
       .mean().round(4).to_string())
    _p('\nза типами шуму (відхилення покриття від номіналу):')
    _p(C.pivot_table(index='noise_type', columns='name', values='coverage_gap',
                     aggfunc='mean').round(4).to_string())


# -------------------------------------------------------------------- verify

def cmd_verify(args) -> None:
    from .analysis.verify_noise import (level_fidelity, level_fidelity_summary,
                                        struct_locality_check, trivial_separability)

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('verify', cfg, printer=_p,
                    artifacts=['07_reporting/noise_verification.json',
                               '07_reporting/noise_level_fidelity.csv',
                               '07_reporting/noise_trivial_separability.csv',
                               '07_reporting/noise_struct_locality.csv']) as ctx:
        _cmd_verify_body(cfg, ctx.paths, level_fidelity, level_fidelity_summary,
                         struct_locality_check, trivial_separability)


def _cmd_verify_body(cfg, paths, level_fidelity, level_fidelity_summary,
                     struct_locality_check, trivial_separability) -> None:
    """Тіло верифікації: виділено, щоб журнал прогону обіймав її цілком."""
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')

    fid = level_fidelity(meta)
    fid.to_csv(paths.reporting / 'noise_level_fidelity.csv', index=False)
    summ = level_fidelity_summary(meta)
    sep = trivial_separability(meta, seed=int(cfg['seed']))
    sep.to_csv(paths.reporting / 'noise_trivial_separability.csv', index=False)
    loc = struct_locality_check(meta)
    if len(loc):
        loc.to_csv(paths.reporting / 'noise_struct_locality.csv', index=False)

    _p('=== Верифікація генератора шуму (п. 2.3.1) ===')
    _p(f'  макс. відхилення фактичного рівня від заданого: '
       f'{summ["max_abs_dev_from_nominal"]:.5f}')
    _p(f'  макс. розкид фактичного рівня між типами: {summ["max_spread_across_types"]:.5f}')
    _p('\n  розрізненність типів шуму за тривіальними статистиками (bacc, LODO):')
    _p(sep.groupby('feature_set')[['bacc', 'bacc_random']].mean().round(4).to_string())
    if len(loc):
        _p('\n  локалізація структурованого шуму:')
        _p(loc.round(4).to_string(index=False))
    (paths.reporting / 'noise_verification.json').write_text(
        json.dumps({'fidelity': summ,
                    'trivial_separability': sep.groupby('feature_set')[['bacc', 'bacc_random']]
                    .mean().round(4).to_dict()}, indent=2, ensure_ascii=False), encoding='utf-8')


# ------------------------------------------------------------------ external

def cmd_external(args) -> None:
    from .analysis.external import (convergent_validity, cross_source_agreement,
                                    duplicate_conflict_rates, reclassification_control,
                                    reclassified_compounds, summarize_control)

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)

    xs = cross_source_agreement(paths)
    xs.to_csv(paths.reporting / 'cross_source_agreement.csv', index=False)
    _p('=== Міжджерельна узгодженість анотацій ===')
    _p(xs.round(4).to_string(index=False))
    if 'independent' in xs.columns:
        ind = xs[xs['independent']]
        if len(ind):
            _p(f'\n  лише незалежні за побудовою пари джерел: середня частка '
               f'розбіжностей {ind["disagreement_rate"].mean():.4f} '
               f'(діапазон {ind["disagreement_rate"].min():.4f}-'
               f'{ind["disagreement_rate"].max():.4f}) — емпіричний орієнтир для ε̂')
        dep = xs[~xs['independent']]
        if len(dep):
            _p('  пари, залежні за побудовою (їхня узгодженість не є оцінкою шуму): '
               + ', '.join(f'{r.source_a}/{r.source_b}' for r in dep.itertuples()))

    dup = duplicate_conflict_rates(paths)
    if len(dup):
        dup.to_csv(paths.reporting / 'duplicate_conflicts.csv', index=False)
        _p('\n=== Дублікати з суперечливими мітками ===')
        show = [c for c in ('dataset', 'raw', 'final', 'duplicate_rows',
                            'conflicting_structures', 'conflicting_rows_dropped',
                            'conflict_rate', 'conflict_drop_rate')
                if c in dup.columns]
        _p(dup[show].round(4).to_string(index=False))

    rc = reclassified_compounds(paths)
    rc.to_csv(paths.reporting / 'dilirank_reclassified.csv', index=False)
    _p(f'\n=== DILIrank v1 -> 2.0 ===\n  зіставлено {len(rc)} сполук, '
       f'бінарну мітку змінено для {int(rc["changed"].sum())} '
       f'({rc["changed"].mean():.3%}), категорію — для {int(rc["raw_changed"].sum())}')

    out: dict = {'cross_source': xs.to_dict(orient='records'),
                 'reclassified': {'n_matched': int(len(rc)),
                                  'n_changed': int(rc['changed'].sum())}}
    # контроль за перекласифікацією виконується на вже наявній діагностиці DILIrank
    diag = paths.reporting / 'diagnosis_dilirank' / 'instances.parquet'
    if diag.exists():
        inst = pd.read_parquet(diag)
        ctrl = reclassification_control(paths, inst)
        if ctrl:
            out['reclassification_control'] = ctrl
            _p('\n  контроль: sᵢ перекласифікованих vs решти — '
               f'AUROC={ctrl["auroc_flagged_vs_other"]:.4f} '
               f'(s̄={ctrl["s_mean_flagged"]:.4f} проти {ctrl["s_mean_other"]:.4f})')
    amb = paths.reporting / 'diagnosis_dilirank_ambiguous' / 'instances.parquet'
    if amb.exists():
        inst = pd.read_parquet(amb)
        if 'is_ambiguous' in inst.columns:
            ctrl = summarize_control(inst, 'is_ambiguous')
            out['ambiguous_control'] = ctrl
            _p('\n  контроль: sᵢ Ambiguous vs решти — '
               f'AUROC={ctrl["auroc_flagged_vs_other"]:.4f}')
    cv = convergent_validity(paths)
    if cv:
        out['convergent_validity'] = cv
        _p(f'\n=== Конвергентна валідність ===')
        _p(f'  міжджерельна розбіжність {cv["disagreement_min"]:.3f}-'
           f'{cv["disagreement_max"]:.3f} відповідає рівню шуму окремого джерела '
           f'{cv["implied_eps_min"]:.3f}-{cv["implied_eps_max"]:.3f}')
        for k, v in cv.get('estimates', {}).items():
            if v.get('eps_hat') is not None:
                _p(f'  {k:14s} ε̂={v["eps_hat"]:.4f} '
                   f'[{v["eps_lo"]:.4f}; {v["eps_hi"]:.4f}]')

    (paths.reporting / 'external_validity.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


# ------------------------------------------------------------- ambiguous control

def cmd_ambiguous(args) -> None:
    """Діагностика набору DILIrank, доповненого сполуками Ambiguous (контроль 1)."""
    from .analysis.external import ambiguous_control
    from .data.bundle import bundle_from_frame
    from .inference.diagnose import diagnose_dataset
    from .models.meta.instance import InstanceNoiseModel
    from .training.meta import load_meta_model

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    tab = ambiguous_control(cfg, paths, args.dataset, assigned_label=args.assigned_label)
    _p(f'набір-контроль: {len(tab)} сполук, з них Ambiguous — '
       f'{int(tab["is_ambiguous"].sum())}')
    flags = tab['is_ambiguous'].to_numpy()
    tab = tab.drop(columns=['is_ambiguous', 'scaffold_fold'])
    bundle = bundle_from_frame(cfg, f'{args.dataset}_ambiguous', tab)
    bundle.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])

    ip = paths.models / 'instance_model.joblib'
    res = diagnose_dataset(cfg, bundle, load_meta_model(paths),
                           InstanceNoiseModel.load(ip) if ip.exists() else None)
    inst = res['instance'].assign(is_ambiguous=flags, smiles=bundle.smiles)
    out = paths.reporting / f'diagnosis_{bundle.name}'
    out.mkdir(parents=True, exist_ok=True)
    inst.to_parquet(out / 'instances.parquet', index=False)
    res['history'].to_csv(out / 'history.csv', index=False)

    from .analysis.external import summarize_control
    ctrl = summarize_control(inst, 'is_ambiguous')
    (out / 'summary.json').write_text(json.dumps(
        {'dataset': bundle.name, 'n': bundle.n, **res['prediction'], 'control': ctrl,
         'converged': bool(res['converged']), 'assigned_label': args.assigned_label,
         'history': res['history'].to_dict(orient='records')},
        indent=2, ensure_ascii=False), encoding='utf-8')
    _p(f'  ε̂={res["prediction"]["eps_hat"]:.4f} '
       f'[{res["prediction"]["eps_lo"]:.4f}; {res["prediction"]["eps_hi"]:.4f}]')
    if ctrl:
        _p(f'  sᵢ Ambiguous = {ctrl["s_mean_flagged"]:.4f} проти '
           f'{ctrl["s_mean_other"]:.4f} для решти; AUROC={ctrl["auroc_flagged_vs_other"]:.4f}')


def cmd_pubchem(args) -> None:
    """Збирання власного набору гепатотоксичності з PubChem BioAssay."""
    from .data.sources.pubchem_assays import (LIVER_ASSAYS, assay_summary, build_dataset,
                                      empirical_noise_estimate, search_assays)

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    if args.search:
        aids = search_assays(args.search, retmax=args.retmax)
        tab = assay_summary(aids)
        if len(tab):
            tab = tab[tab['n_cid'] >= args.min_compounds].sort_values('n_cid', ascending=False)
            _p(tab.to_string(index=False))
        else:
            _p('нічого не знайдено')
        return

    tab, stats = build_dataset(paths, min_assays=args.min_assays,
                               pos_threshold=args.pos_threshold)
    raw = Path(cfg['paths']['raw'])
    raw = raw if raw.is_absolute() else Path(__file__).resolve().parents[2] / raw
    tab.to_csv(raw / 'hepatox_pc.csv', index=False)
    stats.to_csv(raw / 'hepatox_pc_assays.csv', index=False)

    _p('\n' + stats.to_string(index=False))
    emp = empirical_noise_estimate(tab)
    _p(f'\nсполук із не менш ніж {args.min_assays} аналізами: {len(tab)}')
    _p(f'з бінарною міткою: {int(tab["label"].notna().sum())} '
       f'(позитивних {int((tab["label"] == 1).sum())}, '
       f'негативних {int((tab["label"] == 0).sum())})')
    _p(f'неоднозначних: {int(tab["ambiguous"].sum())}')
    _p(f'\nемпірична оцінка рівня шуму за міжаналізною розбіжністю: '
       f'ε ≈ {emp["implied_epsilon"]:.4f} '
       f'(середня попарна розбіжність {emp["mean_pairwise_disagreement"]:.4f})')
    _p(f'\nзбережено: {raw / "hepatox_pc.csv"}')
    _p('далі виконайте `python -m hepatox_noise.preprocessing.standardize`, щоб долучити '
       'набір до конвеєра')


def cmd_audit(args) -> None:
    """Перебудова переліку для куратора з уже збережених артефактів діагностики.

    Не потребує повторного навчання ансамблю: використовує instances.parquet,
    summary.json та перелік кластерів, збережені попереднім прогоном diagnose.
    """
    from .inference.audit import audit_summary, build_audit, save_audit
    from .models.meta.instance import InstanceNoiseModel
    from .noise.clusters import get_clusters

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    ip = paths.models / 'instance_model.joblib'
    inst_model = InstanceNoiseModel.load(ip) if ip.exists() else None

    dirs = ([paths.reporting / f'diagnosis_{args.dataset}'] if args.dataset
            else sorted(p.parent for p in paths.reporting.glob('diagnosis_*/summary.json')))
    for d in dirs:
        sp, pp = d / 'summary.json', d / 'instances.parquet'
        if not (sp.exists() and pp.exists()):
            _p(f'{d.name}: немає артефактів діагностики, пропускаю')
            continue
        summary = json.loads(sp.read_text(encoding='utf-8'))
        inst = pd.read_parquet(pp)
        if 's_noisy' not in inst.columns:
            _p(f'{d.name}: у таблиці немає оцінок sᵢ, пропускаю')
            continue
        smiles = inst['smiles'].astype(str).tolist()

        clusters = None
        clusters_tab = None
        cp = d / 'suspicious_clusters.csv'
        if cp.exists():
            clusters_tab = pd.read_csv(cp)
            from .data.representations import ecfp_bitvects

            class _B:        # мінімальний носій фінгерпринтів для get_clusters
                pass

            b = _B()
            b.smiles = smiles
            b.fps = ecfp_bitvects(smiles, cfg.data['ecfp']['radius'],
                                  cfg.data['ecfp']['n_bits'])
            clusters = get_clusters(b, cfg.noise['struct']['cluster_mode'],
                                    float(cfg.noise['struct']['butina_cutoff']),
                                    list(cfg.noise['struct'].get('cutoff_ladder', [])) or None,
                                    float(cfg.noise['struct'].get('target_coverage', 0.6)))

        audit = build_audit(inst, smiles, float(summary.get('eps_hat', 0.0)), inst_model,
                            clusters=clusters, clusters_tab=clusters_tab)
        asum = audit_summary(audit, float(summary.get('eps_hat', 0.0)))
        save_audit(d, audit, asum)
        summary['audit'] = asum
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        _p(f'{d.name}: {asum["n_high"]} високого пріоритету, '
           f'{asum["n_medium"]} середнього, зміну мітки запропоновано для '
           f'{asum.get("n_flip_suggested_high", 0)} з них')


# --------------------------------------------------------------------- spike

def cmd_spike(args) -> None:
    """Наскрізна валідація з відомою ґрунт-правдою на реальному наборі."""
    from .analysis.spike import run_spike_study
    from .models.meta.instance import InstanceNoiseModel
    from .training.meta import load_meta_model

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))
    ip = paths.models / 'instance_model.joblib'
    tab = run_spike_study(cfg, paths, args.dataset, load_meta_model(paths),
                          InstanceNoiseModel.load(ip) if ip.exists() else None,
                          levels=args.levels, types=args.types, eps_base=args.eps_base)
    out = paths.reporting / f'spike_{args.dataset}.csv'
    tab.to_csv(out, index=False)

    sp = tab[tab['noise_type'] != 'NONE']
    _p(f'\n=== Наскрізна валідація на наборі {args.dataset} ===')
    _p(sp[['noise_type', 'eps_spike', 'eps_expected', 'eps_hat', 'error',
           'expected_in_ci', 'type_pred', 'instance_auroc']].round(4).to_string(index=False))
    _p(f'\n  MAE відносно очікуваного рівня: {sp["error"].abs().mean():.4f}')
    _p(f'  систематичне зміщення: {sp["error"].mean():+.4f}')
    _p(f'  очікуване значення в 90% ДІ: {sp["expected_in_ci"].mean():.1%} випадків')
    _p(f'  тип внесеного шуму визначено правильно: '
       f'{(sp["type_pred"] == sp["noise_type"]).mean():.1%} випадків')
    _p(f'  середній AUROC(s) щодо саме внесених перевертань: '
       f'{sp["instance_auroc"].mean():.4f}')
    _p(f'\n  артефакт: {out}')


def _lodo_predictions(paths, arch: str | None = None):
    """Прогнози LODO для основної схеми перевірки.

    Таблиця містить прогнози всіх схем (ADR-0004), тому один uid трапляється в
    ній кілька разів. Для досліджень береться найсуворіша доступна схема —
    інакше ε̂ підставлялося б із тієї схеми, що протікає, і цінність оцінки
    виявилася б завищеною.
    """
    lp = paths.reporting / 'lodo_predictions.parquet'
    if not lp.exists():
        return None, None
    preds = pd.read_parquet(lp)
    scheme = None
    if 'scheme' in preds.columns:
        have = set(preds['scheme'])
        scheme = next((s for s in ('lodo_oe', 'losfo', 'lodo') if s in have), None)
        if scheme:
            preds = preds[preds['scheme'] == scheme]
    if arch:
        preds = preds[preds['arch'] == arch]
    return preds, scheme


def cmd_robustness(args) -> None:
    """Дослідження цінності оцінки ε̂ для шумостійкого навчання."""
    from .analysis.robustness import (run_study, select_uids, summarize,
                                      value_of_knowledge)

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    bundle_arch = json.loads((paths.models / 'meta_model.json').read_text(encoding='utf-8'))
    preds, scheme = _lodo_predictions(paths, bundle_arch['arch'])
    if preds is None:
        _p('немає lodo_predictions.parquet — спершу виконайте train-meta')
        return
    _p(f'оцінки ε̂ взято зі схеми {scheme}')

    uids = select_uids(meta, args.levels, args.datasets, args.types)
    if args.limit:
        uids = uids[:args.limit]
    _p(f'мета-прикладів у дослідженні: {len(uids)}')

    tab = run_study(cfg, paths, uids, meta, preds)
    if tab.empty:
        _p('жодного результату')
        return
    suffix = f'_{args.datasets[0]}' if args.datasets and len(args.datasets) == 1 else ''
    tab.to_parquet(paths.reporting / f'robustness{suffix}.parquet', index=False)
    summarize(tab).to_csv(paths.reporting / f'robustness_summary{suffix}.csv', index=False)
    vok = value_of_knowledge(tab)
    vok.to_csv(paths.reporting / f'robustness_value{suffix}.csv', index=False)

    _p('\n=== Якість щодо ІСТИННИХ міток (AUROC) за методом і заданим рівнем шуму ===')
    piv = tab.pivot_table(index='method', columns='eps_source', values='auroc', aggfunc='mean')
    order = [c for c in ('none', 'default10', 'default20', 'estimated', 'oracle')
             if c in piv.columns]
    _p(piv[order].round(4).to_string())
    _p('\n=== Приріст AUROC відносно навчання без корекції ===')
    _p(vok.round(4).to_string(index=False))
    _p('\n=== За типами шуму (AUROC, лише методи з корекцією) ===')
    sub = tab[tab['method'].isin(['prune', 'reweight', 'smooth', 'forward'])]
    _p(sub.pivot_table(index='noise_type', columns='eps_source', values='auroc',
                       aggfunc='mean')[order].round(4).to_string())
    _p('\n=== За рівнем шуму ===')
    sub = sub.assign(level=pd.cut(sub['eps_true'], [0, 0.08, 0.17, 0.26, 0.5]))
    _p(sub.pivot_table(index='level', columns='eps_source', values='auroc',
                       aggfunc='mean', observed=True)[order].round(4).to_string())


# -------------------------------------------------------------------- report

def cmd_surface(args) -> None:
    """Поверхня хибної специфікації: якість за (справжній ε x заданий ε)."""
    from .analysis.robustness import (EPS_GRID, EPS_METHODS, FREE_METHODS,
                                      optimal_assumed, overcorrection_cost,
                                      run_surface, select_surface_uids, surface_pivot)

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')

    arch = None
    mj = paths.models / 'meta_model.json'
    if mj.exists():
        arch = json.loads(mj.read_text(encoding='utf-8')).get('arch')
    preds, scheme = _lodo_predictions(paths, arch)
    if scheme:
        _p(f'оцінки ε̂ взято зі схеми {scheme}')

    grid = tuple(args.grid) if args.grid else EPS_GRID
    uids = select_surface_uids(meta, tuple(args.levels), args.datasets, args.types)
    if args.limit:
        uids = uids[:args.limit]
    _p(f'копій набору в дослідженні: {len(uids)}, точок сітки ε: {len(grid)}')

    methods = tuple(args.methods) if args.methods else EPS_METHODS
    free = tuple(args.free_methods) if args.free_methods is not None else FREE_METHODS
    n_fits = len(uids) * (len(methods) * len(grid) + len(free)) * int(cfg.ensemble['n_folds'])
    _p(f'методи з параметром ε: {", ".join(methods)}; без ε: {", ".join(free) or "—"}')
    _p(f'орієнтовна кількість навчань: {n_fits}')

    tab = run_surface(cfg, paths, uids, meta, eps_grid=grid, preds=preds,
                      methods=methods, free_methods=free)
    if tab.empty:
        _p('жодного результату')
        return
    tab.to_csv(paths.reporting / 'surface_raw.csv', index=False)
    opt = optimal_assumed(tab)
    opt.to_csv(paths.reporting / 'surface_optimal.csv', index=False)
    cost = overcorrection_cost(tab)
    cost.to_csv(paths.reporting / 'surface_cost.csv', index=False)

    for method in sorted(tab.loc[~tab['eps_free'], 'method'].unique()):
        piv = surface_pivot(tab, method)
        if piv.empty:
            continue
        _p(f'\n=== {method}: AUROC за (рядок = справжній ε, стовпець = заданий ε) ===')
        _p(piv.to_string())

    _p('\n=== Оптимальний заданий рівень проти справжнього ===')
    _p(opt.round(4).to_string(index=False))
    _p('\n=== Втрата якості залежно від похибки задання ε ===')
    _p(cost.round(4).to_string(index=False))


def cmd_folds_ablation(args) -> None:
    """Вплив стратифікації каркасних фолд за міткою (п. 4 наукового аудиту)."""
    from .analysis import folds_ablation as fa

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))

    comp = fa.fold_composition(cfg, paths, args.datasets or list(cfg.data['base_datasets']))
    if comp.empty:
        _p('немає підготовлених таблиць — спершу `prepare`')
        return
    comp.to_csv(paths.reporting / 'folds_composition.csv', index=False)
    _p('=== Склад фолд за двома схемами ===')
    _p(fa.composition_summary(comp).round(4).to_string(index=False))

    if args.no_ensemble:
        return

    _p(f'\n=== Вплив на поведінку ансамблю: {args.dataset} ===')
    df = fa.run_ablation(cfg, paths, args.dataset, args.levels, args.types,
                         models=args.models, repeats=args.repeats)
    if df.empty:
        _p('жодного результату')
        return
    df.to_csv(paths.reporting / 'folds_ablation.csv', index=False)
    cmp_ = fa.compare(df)
    cmp_.to_csv(paths.reporting / 'folds_compare.csv', index=False)
    _p(cmp_.round(4).to_string(index=False))


def cmd_regime(args) -> None:
    """Розклад похибки метамоделі за режимом перенесення (ADR-0006)."""
    from .analysis import domain_regime as dr

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    preds = pd.read_parquet(paths.reporting / 'lodo_predictions.parquet')
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    ovp = paths.reporting / 'overlap_matrix.csv'
    overlap = pd.read_csv(ovp, index_col=0) if ovp.exists() else None

    d = dr.decompose(preds, meta, overlap, scheme=args.scheme)
    d.to_csv(paths.reporting / 'domain_regime.csv', index=False)
    _p(f'=== Розклад за режимом перенесення, схема {args.scheme} ===')
    _p(d.round(4).to_string(index=False))

    arch = args.arch
    if arch is None:
        import json
        mm = paths.models / 'meta_model.json'
        arch = json.loads(mm.read_text())['arch'] if mm.exists() else 'qrf'
    pd_ = dr.per_dataset(preds, meta, overlap, arch, scheme=args.scheme)
    pd_.to_csv(paths.reporting / 'domain_regime_per_dataset.csv', index=False)
    _p(f'\n=== Похибка та зсув за наборами ({arch}) ===')
    _p(pd_.round(4).to_string(index=False))


def cmd_group_curve(args) -> None:
    """Крива навчання за кількістю базових наборів."""
    from .analysis import group_curve as gc

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    ovp = paths.reporting / 'overlap_matrix.csv'
    overlap = pd.read_csv(ovp, index_col=0) if ovp.exists() else None

    out = paths.reporting / 'group_curve.csv'
    if out.exists() and not args.force:
        curve = pd.read_csv(out)
        _p(f'беру готову криву з {out.name} (--force щоб перерахувати)')
    else:
        curve = gc.run_curve(cfg, meta, overlap, arch=args.arch,
                             scheme=args.scheme, repeats=args.repeats,
                             max_features=args.max_features, seed=int(cfg['seed']))
        curve.to_csv(out, index=False)
    if curve.empty:
        _p('жодного результату')
        return

    s = gc.summarize(curve)
    s.to_csv(paths.reporting / 'group_curve_summary.csv', index=False)
    _p('=== Якість за кількістю навчальних наборів ===')
    _p(s.round(4).to_string(index=False))
    for metric in ('r2', 'type_bacc'):
        _p(f'\n=== Приріст {metric} від ще одного набору ===')
        _p(gc.marginal_gain(s, metric).round(4).to_string(index=False))


def cmd_build_corpus(args) -> None:
    """Зведення клінічних джерел в один корпус (ADR-0006)."""
    from .data.sources import clinical_corpus as cc

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    df = cc.build(cfg, paths)
    for k, v in cc.summary(df).items():
        _p(f'  {k:28s} {v}')
    _p(f'-> {paths.primary / "clinical.parquet"}')


def cmd_chemberta_ablation(args) -> None:
    """Донавчання трансформера проти замороженого кодувальника (п. 2.2.1)."""
    from .analysis import chemberta_ablation as ca

    cfg = load_config(args.config, getattr(args, "overrides", None))
    paths = Paths.from_cfg(cfg)
    set_seed(int(cfg['seed']))

    df = ca.run_ablation(cfg, paths, args.dataset, args.levels, args.types,
                         repeats=args.repeats)
    if df.empty:
        _p('жодного результату')
        return
    df.to_csv(paths.reporting / 'chemberta_ablation.csv', index=False)
    s = ca.summarize(df)
    s.to_csv(paths.reporting / 'chemberta_summary.csv', index=False)
    cmp_ = ca.compare(df)
    cmp_.to_csv(paths.reporting / 'chemberta_compare.csv', index=False)

    _p('=== Зведення за режимами ===')
    _p(s.round(4).to_string(index=False))
    _p('\n=== Парне порівняння (критерій Вілкоксона) ===')
    _p(cmp_.round(4).to_string(index=False))


def cmd_report(args) -> None:
    from .reporting.report import build_report

    from .pipelines.runner import journalled
    from .reporting.figure_data import FIGURES

    cfg = load_config(args.config, getattr(args, "overrides", None))
    # Рисунки оголошуються поіменно з того самого реєстру, з якого записка
    # бере їхні номери: інакше зв'язок «рисунок -> прогін» лишався б
    # невстановленим саме для тих рисунків, що в записці й наведені.
    малюнки = [f'07_reporting/figures/{fid}.png' for fid in FIGURES]
    with journalled('report', cfg, printer=_p, artifacts=малюнки) as ctx:
        p = build_report(cfg, ctx.paths)
    _p(f'звіт: {p}')


def cmd_sources(args) -> None:
    """Паспорт джерел: кінцева точка, правило бінаризації, залежності."""
    from .reporting import sources as S

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('sources', cfg,
                    artifacts=['07_reporting/SOURCES.md'],
                    printer=_p) as ctx:
        out = S.write_doc(ctx.paths)
    _p(S.dependency_note())
    _p(f'паспорт джерел: {out}')


def cmd_paired(args) -> None:
    """Парні різниці шумостійкого навчання проти навчання без корекції."""
    from .analysis import baselines as B

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('paired', cfg,
                    artifacts=['07_reporting/robustness_paired.csv'],
                    printer=_p) as ctx:
        out = B.write_paired(ctx.paths)
    _p(pd.read_csv(out).round(5).to_string(index=False))
    _p(f'парні різниці: {out}')


def cmd_baselines(args) -> None:
    """Базові методи оцінювання рівня шуму: з чим слід порівнювати."""
    from .analysis import baselines as B

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('baselines', cfg,
                    artifacts=['07_reporting/baselines_summary.csv',
                               '07_reporting/baselines_comparison.csv'],
                    params={'limit': getattr(args, 'limit', None)},
                    printer=_p) as ctx:
        paths = ctx.paths
        out = B.write(cfg, paths, limit=getattr(args, 'limit', None),
                      progress=lambda i, n, k: _p(f'{i}/{n} {k}')
                      if i % 20 == 0 else None)
        B.write_comparison(cfg, paths)
    _p(pd.read_csv(paths.reporting / 'baselines_comparison.csv')
       .round(4).to_string(index=False))
    _p(f'базові методи: {out}')


def cmd_counts(args) -> None:
    """Ланцюжок підрахунків: від сирого запису до шарда.

    Числа обсягів у записці наведені в чотирьох місцях і не сходяться, бо
    належать різним етапам опрацювання, а етап ніде не названий. Команда
    будує ланцюжок явно.
    """
    from .reporting import counts as C

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('counts', cfg, printer=_p,
                    artifacts=['07_reporting/counts_chain.csv',
                               '07_reporting/counts_shards.csv']) as ctx:
        paths = ctx.paths
        p1 = C.write(cfg, paths)
        p2 = C.write_shards(cfg, paths)
        amb = C.ambiguous_control_size(cfg, paths)
    _p(f'ланцюжок: {p1}')
    _p(f'шарди: {p2}')
    if amb:
        _p(f"контрольний набір з неоднозначними: {amb['базових_сполук']} + "
           f"{amb['долучено']} = {amb['контрольний_набір']} "
           f"(унікальних неоднозначних {amb['неоднозначних_унікальних']}, "
           f"з них уже в базі {amb['з_них_уже_в_базі']})")


def cmd_tables(args) -> None:
    """Таблиці записки з артефактів + числа для прози.

    Друкує перелік збоїв, а не падає на першому: таблиця, артефакту якої ще
    немає, — це нормальний стан під час доопрацювання, і решту таблиць через
    неї втрачати не варто.
    """
    from .reporting import tables as T

    from .pipelines.runner import journalled

    cfg = load_config(args.config, getattr(args, "overrides", None))
    with journalled('tables', cfg, printer=_p,
                    artifacts=['07_reporting/cli_commands.csv',
                               '07_reporting/tables/values.json']) as ctx:
        paths = ctx.paths
        write_command_list(paths)
        out, values, problems = T.write_all(paths)
    _p(f'таблиць обчислено: {len(T.BUILDERS) - len(problems)} з {len(T.BUILDERS)}')
    _p(f'чисел для прози: {len(values)}')
    for line in problems:
        _p(f'  не обчислено — {line}')
    _p(f'каталог: {out}')


def write_command_list(paths: Paths) -> Path:
    """Записати перелік команд із власного парсера в артефакт.

    Табл. 3.4 записки раніше набиралася руками й відстала на шість команд.
    Перелік пише сам інтерфейсний шар, бо лише він знає свій парсер, а
    шар звітності читає готовий артефакт: звітність не має імпортувати
    інтерфейс (ADR-0001).
    """
    import csv

    ap = build_parser()
    рядки = []
    for action in ap._subparsers._group_actions:                   # noqa: SLF001
        # Опис береться з `help` підпарсера: саме його автор команди пише
        # для людини. `description` тут не заповнюється, а `format_usage`
        # дає рядок виклику, не призначення.
        for вибір in getattr(action, '_choices_actions', []):      # noqa: SLF001
            рядки.append((вибір.dest, (вибір.help or '').strip() or '—'))
    out = paths.reporting / 'cli_commands.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['команда', 'призначення'])
        w.writerows(рядки)
    return out


# ---------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser('hepatox-noise', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', '--profile', dest='config', default=None,
                    metavar='ПРОФІЛЬ',
                    help='профіль із src/configs/profiles (default, smoke, '
                         'convergence) або шлях до YAML')
    ap.add_argument('--set', dest='overrides', action='append',
                    metavar='КЛЮЧ=ЗНАЧЕННЯ',
                    help='перевизначити значення конфігурації, напр. '
                         '--set data.max_n=500; можна вказувати кілька разів')
    sub = ap.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('prepare', help='підготовка та стандартизація базових наборів')
    s.add_argument('--datasets', nargs='*')
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser('generate', help='породження мета-прикладів')
    s.add_argument('--datasets', nargs='*')
    s.add_argument('--limit', type=int, default=None)
    s.add_argument('--force', action='store_true')
    s.add_argument('--collect', action='store_true')
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser('harvest', help='зібрати мета-таблиці з кешу (частковий прогін)')
    s.add_argument('--datasets', nargs='*')
    s.set_defaults(fn=cmd_harvest)

    s = sub.add_parser('train-meta', help='Meta Layer: схеми перевірки + фінальна модель')
    s.add_argument('--max-features', type=int, default=120)
    s.add_argument('--schemes', nargs='*',
                   help='які схеми перевірки рахувати (lodo, losfo, lodo_oe)')
    s.set_defaults(fn=cmd_train_meta)

    s = sub.add_parser('instance', help='модель зашумленості окремої мітки')
    s.set_defaults(fn=cmd_instance)

    s = sub.add_parser('diagnose', help='діагностика набору даних')
    s.add_argument('--dataset', default='dilirank')
    s.add_argument('--csv', default=None, help='CSV зі стовпцями smiles,label')
    s.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser('conformal', help='шумостійке конформне калібрування')
    s.add_argument('--limit', type=int, default=60)
    s.add_argument('--sensitivity', type=int, default=5)
    s.set_defaults(fn=cmd_conformal)

    s = sub.add_parser('verify', help='верифікація генератора шуму')
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser('external', help='зовнішня валідність')
    s.set_defaults(fn=cmd_external)

    s = sub.add_parser('ambiguous', help='контроль на сполуках Ambiguous')
    s.add_argument('--dataset', default='dilirank')
    s.add_argument('--assigned-label', type=int, default=-1,
                   help='-1 = випадкове призначення міток (за замовчуванням)')
    s.set_defaults(fn=cmd_ambiguous)

    s = sub.add_parser('spike', help='наскрізна валідація з відомою ґрунт-правдою')
    s.add_argument('--dataset', default='dilirank')
    s.add_argument('--levels', type=float, nargs='*', default=[0.05, 0.10, 0.20, 0.30])
    s.add_argument('--types', nargs='*',
                   default=['SYM', 'ASYM', 'STRUCT', 'IDN'])
    s.add_argument('--eps-base', type=float, default=None,
                   help='власний рівень шуму набору, якщо вже відомий (економить один прогін)')
    s.set_defaults(fn=cmd_spike)

    s = sub.add_parser('pubchem', help='зібрати власний набір із PubChem BioAssay')
    s.add_argument('--search', default=None, help='пошук аналізів за ключовим словом')
    s.add_argument('--retmax', type=int, default=40)
    s.add_argument('--min-compounds', type=int, default=500)
    s.add_argument('--min-assays', type=int, default=2)
    s.add_argument('--pos-threshold', type=float, default=0.5)
    s.set_defaults(fn=cmd_pubchem)

    s = sub.add_parser('audit', help='перебудувати перелік для куратора')
    s.add_argument('--dataset', default=None, help='назва діагностики; за умовчанням усі')
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser('robustness', help='цінність оцінки ε̂ для шумостійкого навчання')
    s.add_argument('--levels', type=float, nargs='*', default=[0.05, 0.11, 0.20, 0.36])
    s.add_argument('--datasets', nargs='*')
    s.add_argument('--types', nargs='*')
    s.add_argument('--limit', type=int, default=None)
    s.set_defaults(fn=cmd_robustness)

    s = sub.add_parser('surface', help='поверхня хибної специфікації рівня шуму')
    s.add_argument('--levels', type=float, nargs='*',
                   default=[0.05, 0.10, 0.20, 0.30, 0.40])
    s.add_argument('--grid', type=float, nargs='*', default=None,
                   help='сітка заданих рівнів ε (за умовчанням 0..0.45 з кроком 0.05)')
    s.add_argument('--datasets', nargs='*')
    s.add_argument('--types', nargs='*')
    s.add_argument('--limit', type=int, default=None)
    s.add_argument('--methods', nargs='*',
                   help='методи корекції, що приймають ε (за умовчанням усі)')
    s.add_argument('--free-methods', nargs='*', dest='free_methods', default=None,
                   help='методи без параметра ε; порожній перелік — не рахувати')
    s.set_defaults(fn=cmd_surface)

    s = sub.add_parser('folds-ablation',
                       help='вплив стратифікації каркасних фолд за міткою')
    s.add_argument('--datasets', nargs='*', help='набори для аналізу складу фолд')
    s.add_argument('--dataset', default='hepatox_pc__s1of3',
                   help='набір для прогону ансамблю (найнезбалансованіший)')
    s.add_argument('--levels', type=float, nargs='*', default=[0.08, 0.20])
    s.add_argument('--types', nargs='*', default=['SYM', 'STRUCT'])
    s.add_argument('--models', nargs='*', default=['rf', 'xgb', 'dmpnn'])
    s.add_argument('--repeats', type=int, default=1)
    s.add_argument('--no-ensemble', action='store_true', dest='no_ensemble',
                   help='лише склад фолд, без навчання ансамблю')
    s.set_defaults(fn=cmd_folds_ablation)

    s = sub.add_parser('chemberta-ablation',
                       help='донавчання трансформера проти замороженого кодувальника')
    s.add_argument('--dataset', default='dilirank')
    s.add_argument('--levels', type=float, nargs='*', default=[0.08, 0.20])
    s.add_argument('--types', nargs='*', default=['SYM', 'STRUCT'])
    s.add_argument('--repeats', type=int, default=1)
    s.set_defaults(fn=cmd_chemberta_ablation)

    s = sub.add_parser('regime',
                       help='розклад похибки за режимом перенесення (ADR-0006)')
    s.add_argument('--scheme', default='lodo_oe')
    s.add_argument('--arch', default=None,
                   help='архітектура для розкладу за наборами; типово — обрана')
    s.set_defaults(fn=cmd_regime)

    s = sub.add_parser('group-curve',
                       help='крива навчання за кількістю базових наборів')
    s.add_argument('--arch', default='qrf')
    s.add_argument('--scheme', default='lodo_oe')
    s.add_argument('--repeats', type=int, default=5)
    s.add_argument('--max-features', type=int, default=120, dest='max_features')
    s.add_argument('--force', action='store_true', help='перерахувати, а не брати готову')
    s.set_defaults(fn=cmd_group_curve)

    s = sub.add_parser('build-corpus',
                       help='звести клінічні джерела в один корпус (ADR-0006)')
    s.set_defaults(fn=cmd_build_corpus)

    s = sub.add_parser('report', help='зведений звіт')
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser('counts',
                       help='ланцюжок підрахунків: сирий запис -> шард')
    s.set_defaults(fn=cmd_counts)

    s = sub.add_parser('sources',
                       help='паспорт джерел: кінцева точка, правило, залежності')
    s.set_defaults(fn=cmd_sources)

    s = sub.add_parser('paired',
                       help='парні різниці шумостійкого навчання з ДІ')
    s.set_defaults(fn=cmd_paired)

    s = sub.add_parser('baselines',
                       help='базові методи: Cleanlab, суміш гаусіан, медіана')
    s.add_argument('--limit', type=int, default=None,
                   help='узяти лише стільки копій (для швидкої перевірки)')
    s.set_defaults(fn=cmd_baselines)

    s = sub.add_parser('tables', help='таблиці записки з артефактів + числа прози')
    s.set_defaults(fn=cmd_tables)

    s = sub.add_parser('env', help='версії бібліотек')
    s.set_defaults(fn=lambda a: _p(json.dumps(env_versions(), indent=2)))

    s = sub.add_parser('paths', help='обчислені шляхи до шарів даних (ADR-0001)')
    s.set_defaults(fn=cmd_paths)

    s = sub.add_parser('config', help='підсумкова конфігурація після композиції')
    s.set_defaults(fn=cmd_config)
    return ap


def cmd_paths(args) -> None:
    """Куди саме конвеєр буде читати й писати.

    Шари задаються конвенцією і можуть бути перевизначені профілем, тому перед
    довгим прогоном варто переконатися, що шляхи ті, які очікуються — особливо
    для профілів із власними вихідними шарами (smoke, convergence).
    """
    from .core.config import available_profiles, resolve_config

    cfg = load_config(args.config, getattr(args, 'overrides', None))
    paths = Paths.from_cfg(cfg)
    _p(f'профіль:  {resolve_config(args.config)}')
    _p(f'доступні: {", ".join(available_profiles())}')
    _p('')
    for layer, path in paths.describe().items():
        marker = '' if Path(path).exists() else '   (ще не створено)'
        _p(f'  {layer:12} {path}{marker}')


def cmd_config(args) -> None:
    """Підсумкова конфігурація: компоненти + відхилення профілю + --set."""
    cfg = load_config(args.config, getattr(args, 'overrides', None))
    _p(yaml.safe_dump(dict(cfg), allow_unicode=True, sort_keys=False,
                      default_flow_style=False))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
