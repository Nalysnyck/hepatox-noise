"""Дослідження цінності оцінки ε̂ для шумостійкого навчання.

Перевіряється центральна прикладна гіпотеза роботи: методи навчання, стійкі до
шуму розмітки, приймають рівень шуму як вхідний параметр, і **точність такого
методу залежить від того, наскільки правильно цей параметр задано**. Якщо так,
система оцінювання ε̂ має прикладну цінність; якщо точність нечутлива до
параметра або стандартне значення «за замовчуванням» працює так само добре,
потреби в оцінюванні немає.

Схема експерименту. Для кожної зашумленої копії набору (мета-приклада, для якого
істинний рівень шуму відомий за побудовою, а оцінка ε̂ отримана за схемою
leave-one-dataset-out, тобто без використання цього набору під час навчання
метамоделі) навчаються шумостійкі моделі з **однаковою архітектурою**, але з
різним заданим рівнем шуму:

  * `none`      — корекція не застосовується (ε = 0);
  * `oracle`    — точно відомий істинний рівень (недоступний на практиці);
  * `estimated` — оцінка ε̂ розробленої системи;
  * `default20` — стандартне значення 0,20, що типово приймається в літературі
                  як «типовий рівень шуму» без вимірювання;
  * `default10` — те саме зі значенням 0,10.

Навчання відбувається на **спостережуваних** (зашумлених) мітках, а оцінювання —
на **істинних** мітках відкладених каркасних фолд. Різниця між `oracle` та
`default*` показує ціну незнання рівня шуму, а різниця між `oracle` та
`estimated` — залишкову втрату від похибки оцінювання.

Методи корекції:
  * `prune`     — вилучення ⌈ε·n⌉ навчальних прикладів з найбільшими втратами
                  (довірче оцінювання/обрізання даних);
  * `reweight`  — вагування прикладів апостеріорною ймовірністю правильності
                  мітки за матрицею шуму;
  * `smooth`    — згладжування мітки з параметром ε;
  * `forward`   — пряма корекція функції втрат (p_obs = Mᵀ p_clean);
  * `plain`     — звичайне навчання без корекції (опорна точка, ε не використовує);
  * `gce`       — узагальнена перехресна енетропія, стійка до шуму без знання ε.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Cfg, Paths
from ..evaluation.conformal.split_cp import noise_matrix
from ..core.metrics import classification_metrics

EPS_SOURCES = ('none', 'oracle', 'estimated', 'default20', 'default10')
EPS_METHODS = ('prune', 'reweight', 'smooth', 'forward')
FREE_METHODS = ('plain', 'gce')


# ------------------------------------------------------------------ базові моделі

def _xgb(cfg: Cfg, seed: int):
    from xgboost import XGBClassifier

    c = cfg.ensemble['xgb']
    return XGBClassifier(n_estimators=int(c['n_estimators']), max_depth=int(c['max_depth']),
                         learning_rate=float(c['learning_rate']), subsample=float(c['subsample']),
                         colsample_bytree=float(c['colsample_bytree']),
                         reg_lambda=float(c['reg_lambda']), n_jobs=1, tree_method='hist',
                         eval_metric='logloss', random_state=seed, verbosity=0)


class _MLP:
    """Невелика нейромережа на тих самих ознаках — спільна основа для методів,
    що потребують диференційовної функції втрат (smooth, forward, gce)."""

    def __init__(self, d_in: int, seed: int, hidden=(256, 64), epochs: int = 60,
                 lr: float = 1e-3, dropout: float = 0.2):
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        layers: list = []
        d = d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.mu = self.sd = None

    def fit(self, X, y, loss_fn, batch_size: int = 128):
        import torch

        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        for _ in range(self.epochs):
            self.net.train()
            for s in range(0, n, batch_size):
                idx = rng.permutation(n)[s:s + batch_size] if s == 0 else \
                    rng.integers(0, n, size=min(batch_size, n))
                logits = self.net(Xt[idx]).squeeze(-1)
                loss = loss_fn(logits, yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict_proba1(self, X):
        import torch

        self.net.eval()
        with torch.no_grad():
            z = self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32))
            return torch.sigmoid(z).squeeze(-1).numpy()


# ------------------------------------------------------------- функції втрат

def _bce_soft(eps: float):
    """Згладжування мітки: цільове значення зсувається до 1/2 на величину ε."""
    import torch
    import torch.nn.functional as F

    def loss(logits, y):
        target = y * (1.0 - eps) + (1.0 - y) * eps
        return F.binary_cross_entropy_with_logits(logits, target)

    return loss


def _bce_forward(M: np.ndarray):
    """Пряма корекція: модель видає p_clean, а функція втрат порівнює зі
    спостережуваною міткою ймовірність p_obs = Mᵀ p_clean."""
    import torch

    m01 = float(M[0, 1])     # P(obs=1 | true=0)
    m10 = float(M[1, 0])     # P(obs=0 | true=1)

    def loss(logits, y):
        p = torch.sigmoid(logits)
        p_obs = p * (1.0 - m10) + (1.0 - p) * m01
        p_obs = p_obs.clamp(1e-6, 1 - 1e-6)
        return -(y * torch.log(p_obs) + (1 - y) * torch.log(1 - p_obs)).mean()

    return loss


def _gce(q: float = 0.7):
    """Узагальнена перехресна енетропія: втрати обмежені, тому вплив помилкових
    міток не зростає безмежно; знання ε не потрібне."""
    import torch

    def loss(logits, y):
        p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        p_y = y * p + (1 - y) * (1 - p)
        return ((1.0 - p_y ** q) / q).mean()

    return loss


# ------------------------------------------------------------------- методи

def _oof_probabilities(cfg: Cfg, X: np.ndarray, y: np.ndarray, folds: np.ndarray,
                       seed: int) -> np.ndarray:
    """Прогнози out-of-fold усередині навчальної частини — основа для prune/reweight."""
    p = np.full(len(y), float(y.mean()))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if len(np.unique(y[tr])) < 2:
            continue
        m = _xgb(cfg, seed).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def _fit_method(cfg: Cfg, method: str, eps: float, kind: str, kappa: float,
                X_tr: np.ndarray, y_tr: np.ndarray, folds_tr: np.ndarray,
                seed: int, oof: np.ndarray | None = None):
    """Навчає одну модель; повертає функцію, що дає P(y=1).

    `oof` — прогноз out-of-fold усередині навчальної частини. Він не залежить ні
    від методу, ні від заданого рівня шуму, тому обчислюється один раз на фолду
    і передається сюди готовим: це на порядок скорочує обсяг обчислень.
    """
    if method == 'plain':
        m = _xgb(cfg, seed).fit(X_tr, y_tr)
        return lambda Z: m.predict_proba(Z)[:, 1]

    if method == 'prune':
        k = int(round(eps * len(y_tr)))
        if k <= 0:
            m = _xgb(cfg, seed).fit(X_tr, y_tr)
            return lambda Z: m.predict_proba(Z)[:, 1]
        p = oof if oof is not None else _oof_probabilities(cfg, X_tr, y_tr, folds_tr, seed)
        loss = -(y_tr * np.log(np.clip(p, 1e-9, 1)) +
                 (1 - y_tr) * np.log(np.clip(1 - p, 1e-9, 1)))
        keep = np.argsort(loss)[:len(y_tr) - k]
        if len(np.unique(y_tr[keep])) < 2:
            keep = np.arange(len(y_tr))
        m = _xgb(cfg, seed).fit(X_tr[keep], y_tr[keep])
        return lambda Z: m.predict_proba(Z)[:, 1]

    if method == 'reweight':
        M = noise_matrix(eps, kind, float(y_tr.mean()), kappa)
        p = oof if oof is not None else _oof_probabilities(cfg, X_tr, y_tr, folds_tr, seed)
        # P(true=j | x) ∝ p_clean(j|x); апостеріорна ймовірність правильності мітки
        p_clean = np.column_stack([1 - p, p])
        joint = p_clean * M[:, y_tr].T                      # P(true=j, obs=y_i | x)
        w = joint[np.arange(len(y_tr)), y_tr] / np.clip(joint.sum(axis=1), 1e-9, None)
        w = np.clip(w, 0.05, 1.0)
        m = _xgb(cfg, seed).fit(X_tr, y_tr, sample_weight=w)
        return lambda Z: m.predict_proba(Z)[:, 1]

    if method in ('smooth', 'forward', 'gce'):
        if method == 'smooth':
            fn = _bce_soft(float(np.clip(eps, 0.0, 0.49)))
        elif method == 'forward':
            fn = _bce_forward(noise_matrix(eps, kind, float(y_tr.mean()), kappa))
        else:
            fn = _gce()
        m = _MLP(X_tr.shape[1], seed).fit(X_tr, y_tr.astype(float), fn)
        return m.predict_proba1

    raise ValueError(f'unknown method {method}')


# --------------------------------------------------------------- головний цикл

def configurations() -> list[tuple[str, str]]:
    """Перелік конфігурацій (метод, джерело ε)."""
    out = [(m, 'none') for m in FREE_METHODS]
    for m in EPS_METHODS:
        for src in ('oracle', 'estimated', 'default20', 'default10', 'none'):
            out.append((m, src))
    return out


def eps_for_source(src: str, eps_true: float, eps_hat: float) -> float:
    return {'none': 0.0, 'oracle': eps_true, 'estimated': max(eps_hat, 0.0),
            'default20': 0.20, 'default10': 0.10}[src]


def run_for_uid(cfg: Cfg, bundle, y_obs: np.ndarray, y_true: np.ndarray,
                eps_true: float, eps_hat: float, kind: str, kappa: float,
                seed: int) -> list[dict]:
    """Усі конфігурації для однієї зашумленої копії набору."""
    X = np.hstack([bundle.ecfp.astype(np.float32), bundle.desc])
    folds = bundle.folds
    configs = configurations()
    preds = {c: np.full(len(y_obs), np.nan) for c in configs}

    # зовнішній цикл — по фолдах, щоб прогноз out-of-fold усередині навчальної
    # частини обчислювався один раз і використовувався всіма конфігураціями
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if len(np.unique(y_obs[tr])) < 2 or te.sum() == 0:
            continue
        X_tr, y_tr, folds_tr = X[tr], y_obs[tr], folds[tr]
        oof = _oof_probabilities(cfg, X_tr, y_tr, folds_tr, seed)
        for method, src in configs:
            eps = eps_for_source(src, eps_true, eps_hat)
            fn = _fit_method(cfg, method, eps, kind, kappa, X_tr, y_tr, folds_tr,
                             seed, oof=oof)
            preds[(method, src)][te] = fn(X[te])

    rows: list[dict] = []
    for (method, src), pr in preds.items():
        ok = ~np.isnan(pr)
        if ok.sum() < 10:
            continue
        # оцінювання щодо ІСТИННИХ міток; obs_* — щодо спостережуваних, для контролю
        mt = classification_metrics(y_true[ok], pr[ok], prefix='')
        mo = classification_metrics(y_obs[ok], pr[ok], prefix='obs_')
        rows.append({'method': method, 'eps_source': src,
                     'eps_used': eps_for_source(src, eps_true, eps_hat), **mt, **mo})
    return rows


def run_study(cfg: Cfg, paths: Paths, uids: list[str], meta: pd.DataFrame,
              preds: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Дослідження для набору мета-прикладів."""
    from ..data.bundle import load_bundle

    bundles: dict[str, object] = {}
    rows: list[dict] = []
    for i, uid in enumerate(uids):
        row = meta[meta['uid'] == uid]
        if row.empty:
            continue
        row = row.iloc[0]
        ds = str(row['dataset'])
        if ds not in bundles:
            b = load_bundle(cfg, paths, ds, with_graphs=False)
            b.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])
            bundles[ds] = b
        bundle = bundles[ds]

        ip = paths.experiments / 'instances' / f'{uid}.parquet'
        if not ip.exists():
            continue
        inst = pd.read_parquet(ip)
        y_obs = inst['label'].to_numpy(dtype=int)
        y_true = inst['label_true'].to_numpy(dtype=int)
        pr = preds[preds['uid'] == uid]
        eps_hat = float(pr['eps_hat'].iloc[0]) if len(pr) else float('nan')
        if not np.isfinite(eps_hat):
            continue
        kind = str(row['noise_type'])
        kappa = float(row['kappa']) if np.isfinite(row.get('kappa', np.nan)) else 1.0

        out = run_for_uid(cfg, bundle, y_obs, y_true, float(row['eps_actual']),
                          eps_hat, kind, kappa, int(cfg['seed']))
        for r in out:
            r.update({'uid': uid, 'dataset': ds, 'noise_type': kind,
                      'eps_true': float(row['eps_actual']), 'eps_hat': eps_hat,
                      'n': int(len(y_obs))})
        rows.extend(out)
        if verbose:
            best = max(out, key=lambda r: r['auroc']) if out else {}
            print(f'[{ds}] {i + 1}/{len(uids)} {kind} ε={row["eps_actual"]:.3f} '
                  f'(ε̂={eps_hat:.3f}) -> найкраща AUROC {best.get("auroc", 0):.4f} '
                  f'({best.get("method")}/{best.get("eps_source")})', flush=True)
    return pd.DataFrame(rows)


def select_uids(meta: pd.DataFrame, levels: list[float], datasets: list[str] | None = None,
                types: list[str] | None = None) -> list[str]:
    """Відбір мета-прикладів, найближчих до заданих рівнів шуму.

    Перелік будується **чергуванням наборів**, а не блоками. Групування за
    (набір, тип) з послідовним обходом давало перелік, у якому спершу йдуть усі
    копії першого набору; обмеження кількості (`--limit`) тоді залишало
    дослідження на одному наборі, і висновок про цінність оцінки ε̂ стосувався
    б лише його. Чергування гарантує, що будь-який префікс покриває різні
    набори, типи й рівні шуму.
    """
    df = meta[meta['noise_type'] != 'CLEAN'].copy()
    if datasets:
        df = df[df['dataset'].isin(datasets)]
    if types:
        df = df[df['noise_type'].isin(types)]
    if df.empty:
        return []

    # Для кожного набору — перелік, упорядкований ЗА РІВНЕМ, по одному типу на
    # рівень, із циклічним зсувом типів між наборами. Так короткий префікс
    # переліку покриває всі набори і весь діапазон рівнів, а типи шуму
    # розподіляються між наборами замість того, щоб вичерпуватись на першому.
    kinds = sorted(df['noise_type'].unique())
    per_dataset: dict[str, list[str]] = {}
    for d_i, (ds, grp_ds) in enumerate(sorted(df.groupby('dataset'), key=lambda t: t[0])):
        picked: list[str] = []
        for k_i, lv in enumerate(levels):
            for off in range(len(kinds)):          # якщо типу немає — беремо наступний
                kind = kinds[(d_i + k_i + off) % len(kinds)]
                grp = grp_ds[grp_ds['noise_type'] == kind]
                if grp.empty:
                    continue
                j = (grp['eps_nominal'] - lv).abs().idxmin()
                uid = str(grp.loc[j, 'uid'])
                if uid not in picked:
                    picked.append(uid)
                break
        per_dataset[ds] = picked

    out: list[str] = []
    seen: set[str] = set()
    order = sorted(per_dataset)
    for i in range(max((len(v) for v in per_dataset.values()), default=0)):
        for ds in order:
            lst = per_dataset[ds]
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
    return out


def summarize(tab: pd.DataFrame) -> pd.DataFrame:
    """Зведення: середня якість щодо істинних міток за методом і джерелом ε."""
    g = (tab.groupby(['method', 'eps_source'])[['auroc', 'bacc', 'mcc', 'acc']]
         .agg(['mean', 'std']).round(4))
    return g.reset_index()


def value_of_knowledge(tab: pd.DataFrame) -> pd.DataFrame:
    """Приріст якості від правильно заданого рівня шуму.

    Для кожного методу та кожної зашумленої копії обчислюється різниця AUROC між
    варіантом із заданим джерелом ε та варіантом `none` (без корекції), після чого
    результати усереднюються. Додатково наводиться різниця між `oracle` та
    `estimated` — залишкова втрата через похибку оцінювання, і між `oracle` та
    `default20` — ціна використання стандартного значення замість вимірювання.
    """
    base = tab[tab['eps_source'] == 'none'].set_index(['uid', 'method'])['auroc']
    rows = []
    for (method, src), grp in tab.groupby(['method', 'eps_source']):
        if src == 'none':
            continue
        b = grp.set_index(['uid', 'method']).index.map(lambda k: base.get(k, np.nan))
        delta = grp['auroc'].to_numpy() - np.asarray(b, dtype=float)
        delta = delta[np.isfinite(delta)]
        if not len(delta):
            continue
        rows.append({'method': method, 'eps_source': src, 'n': len(delta),
                     'delta_auroc_mean': float(delta.mean()),
                     'delta_auroc_std': float(delta.std()),
                     'delta_auroc_median': float(np.median(delta)),
                     'share_improved': float((delta > 0).mean())})
    return pd.DataFrame(rows).sort_values(['method', 'eps_source'])


# ================================================================================
# Поверхня хибної специфікації рівня шуму (ADR-0005)
# ================================================================================
#
# Дослідження вище порівнює п'ять дискретних джерел ε. Воно відповідає на питання
# «чи корисна оцінка ε̂», але не показує **форму** залежності якості від заданого
# параметра. Зокрема з нього не видно:
#
#   * що буде, якщо набір насправді чистий, а методові задано ε = 0,20 (ціна
#     *надмірної* корекції) — а це головний аргумент на користь вимірювання ε̂
#     замість стандартного значення «з літератури»;
#   * наскільки плоским є оптимум: якщо якість майже не залежить від ε у широкому
#     діапазоні, точність оцінювання не має практичної цінності;
#   * чи зміщений оптимум відносно справжнього рівня шуму.
#
# Тому обчислюється повна поверхня AUROC(ε_справжній, ε_заданий): для кожної
# зашумленої копії з відомим ε_справжній (включно з чистими копіями, ε = 0) кожен
# метод навчається з усіма значеннями ε_заданий зі сітки.

EPS_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


def run_surface_for_uid(cfg: Cfg, bundle, y_obs: np.ndarray, y_true: np.ndarray,
                        eps_true: float, kind: str, kappa: float, seed: int,
                        eps_grid: tuple[float, ...] = EPS_GRID,
                        methods: tuple[str, ...] = EPS_METHODS,
                        free_methods: tuple[str, ...] = FREE_METHODS) -> list[dict]:
    """Усі точки сітки ε_заданий для однієї копії набору.

    Прогноз out-of-fold усередині навчальної частини не залежить ні від методу,
    ні від заданого рівня шуму, тому обчислюється один раз на фолду і
    використовується всіма точками сітки.
    """
    X = np.hstack([bundle.ecfp.astype(np.float32), bundle.desc])
    folds = bundle.folds

    configs: list[tuple[str, float]] = [(m, float('nan')) for m in free_methods]
    configs += [(m, e) for m in methods for e in eps_grid]
    preds = {c: np.full(len(y_obs), np.nan) for c in configs}

    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if len(np.unique(y_obs[tr])) < 2 or te.sum() == 0:
            continue
        X_tr, y_tr, folds_tr = X[tr], y_obs[tr], folds[tr]
        oof = _oof_probabilities(cfg, X_tr, y_tr, folds_tr, seed)
        for method, eps in configs:
            e = 0.0 if not np.isfinite(eps) else float(eps)
            fn = _fit_method(cfg, method, e, kind, kappa, X_tr, y_tr, folds_tr,
                             seed, oof=oof)
            preds[(method, eps)][te] = fn(X[te])

    rows: list[dict] = []
    for (method, eps), pr in preds.items():
        ok = ~np.isnan(pr)
        if ok.sum() < 10:
            continue
        mt = classification_metrics(y_true[ok], pr[ok], prefix='')
        rows.append({'method': method, 'eps_assumed': float(eps),
                     'eps_free': not np.isfinite(eps), **mt})
    return rows


def select_surface_uids(meta: pd.DataFrame, levels: tuple[float, ...],
                        datasets: list[str] | None = None,
                        types: list[str] | None = None,
                        include_clean: bool = True) -> list[str]:
    """Відбір копій набору, найближчих до заданих рівнів, включно з чистими.

    Рядок ε_справжній = 0 обов'язковий: саме він показує ціну надмірної
    корекції на наборі, який насправді не потребує виправлення.

    Перелік будується **чергуванням рівнів**, а не блоками. Якщо спершу
    перелічити всі чисті копії, а потім усі зашумлені, то обмеження кількості
    (`--limit`) залишить самі чисті копії, і поверхня матиме єдиний рядок.
    Чергування гарантує, що будь-який префікс переліку покриває весь діапазон
    рівнів шуму.
    """
    df = meta.copy()
    if datasets:
        df = df[df['dataset'].isin(datasets)]

    # групи кандидатів: окремо для нульового рівня і для кожного заданого
    groups: list[list[str]] = []
    if include_clean:
        clean = [str(u) for u in df.loc[df['noise_type'] == 'CLEAN', 'uid']]
        if clean:
            groups.append(clean)

    noisy = df[df['noise_type'] != 'CLEAN']
    if types:
        noisy = noisy[noisy['noise_type'].isin(types)]
    for lv in levels:
        if lv <= 0:
            continue
        picked: list[str] = []
        for _, grp in noisy.groupby(['dataset', 'noise_type']):
            j = (grp['eps_nominal'] - lv).abs().idxmin()
            picked.append(str(grp.loc[j, 'uid']))
        if picked:
            groups.append(picked)

    # чергування: по одному з кожної групи, доки щось лишається
    out: list[str] = []
    seen: set[str] = set()
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g) and g[i] not in seen:
                seen.add(g[i])
                out.append(g[i])
    return out


def run_surface(cfg: Cfg, paths: Paths, uids: list[str], meta: pd.DataFrame,
                eps_grid: tuple[float, ...] = EPS_GRID,
                preds: pd.DataFrame | None = None,
                methods: tuple[str, ...] = EPS_METHODS,
                free_methods: tuple[str, ...] = FREE_METHODS,
                verbose: bool = True) -> pd.DataFrame:
    """Поверхня хибної специфікації для переліку копій наборів."""
    from ..data.bundle import load_bundle

    bundles: dict[str, object] = {}
    rows: list[dict] = []
    for i, uid in enumerate(uids):
        row = meta[meta['uid'] == uid]
        if row.empty:
            continue
        row = row.iloc[0]
        ds = str(row['dataset'])
        if ds not in bundles:
            b = load_bundle(cfg, paths, ds, with_graphs=False)
            b.batch_size = int(cfg.ensemble['dmpnn']['batch_size'])
            bundles[ds] = b
        bundle = bundles[ds]

        ip = paths.experiments / 'instances' / f'{uid}.parquet'
        if not ip.exists():
            continue
        inst = pd.read_parquet(ip)
        y_obs = inst['label'].to_numpy(dtype=int)
        y_true = inst['label_true'].to_numpy(dtype=int)
        kind = str(row['noise_type'])
        kappa = float(row['kappa']) if np.isfinite(row.get('kappa', np.nan)) else 1.0
        eps_true = float(row['eps_actual'])

        eps_hat = float('nan')
        if preds is not None:
            pr = preds[preds['uid'] == uid]
            if len(pr):
                eps_hat = float(pr['eps_hat'].iloc[0])

        out = run_surface_for_uid(cfg, bundle, y_obs, y_true, eps_true, kind,
                                  kappa, int(cfg['seed']), eps_grid=eps_grid,
                                  methods=methods, free_methods=free_methods)
        for r in out:
            r.update({'uid': uid, 'dataset': ds, 'noise_type': kind,
                      'eps_true': eps_true, 'eps_hat': eps_hat,
                      'n': int(len(y_obs))})
        rows.extend(out)
        if verbose:
            print(f'[surface] {i + 1}/{len(uids)} {ds} {kind} ε={eps_true:.3f}: '
                  f'{len(out)} точок сітки', flush=True)
    return pd.DataFrame(rows)


def surface_pivot(tab: pd.DataFrame, method: str, metric: str = 'auroc') -> pd.DataFrame:
    """Таблиця метрики за (ε_справжній x ε_заданий) для одного методу."""
    t = tab[(tab['method'] == method) & (~tab['eps_free'])].copy()
    if t.empty:
        return pd.DataFrame()
    t['eps_true_bin'] = t['eps_true'].round(2)
    return (t.pivot_table(index='eps_true_bin', columns='eps_assumed', values=metric,
                          aggfunc='mean').round(4))


def optimal_assumed(tab: pd.DataFrame, metric: str = 'auroc') -> pd.DataFrame:
    """Який заданий рівень шуму насправді оптимальний за кожного справжнього.

    Якщо лінія оптимуму лежить близько до прямої ε_заданий = ε_справжній, то
    задавати методові справжній рівень шуму — правильна стратегія, і оцінка ε̂
    має прикладний сенс. Систематичне відхилення означає, що оптимальний
    параметр корекції не дорівнює рівню шуму, і це потрібно враховувати.
    """
    t = tab[~tab['eps_free']].copy()
    if t.empty:
        return pd.DataFrame()
    t['eps_true_bin'] = t['eps_true'].round(2)
    rows = []
    for (method, et), g in t.groupby(['method', 'eps_true_bin']):
        m = g.groupby('eps_assumed')[metric].mean()
        if m.empty:
            continue
        best = float(m.idxmax())
        at_true = float(m.reindex([round(float(et) / 0.05) * 0.05]).iloc[0]) \
            if round(float(et) / 0.05) * 0.05 in m.index else float('nan')
        rows.append({'method': method, 'eps_true': float(et),
                     'eps_assumed_best': best, 'metric_best': float(m.max()),
                     'metric_at_zero': float(m.get(0.0, np.nan)),
                     'metric_at_default20': float(m.get(0.20, np.nan)),
                     'metric_at_true': at_true,
                     'flatness': float(m.max() - m.min())})
    return pd.DataFrame(rows).sort_values(['method', 'eps_true'])


def overcorrection_cost(tab: pd.DataFrame, metric: str = 'auroc') -> pd.DataFrame:
    """Ціна надмірної та недостатньої корекції як функція похибки задання ε.

    Для кожного рядка поверхні обчислюється похибка задання
    (ε_заданий − ε_справжній) і втрата метрики відносно найкращої точки для того
    самого справжнього рівня. Результат показує, наскільки асиметрична шкода:
    чи однаково шкідливо переоцінити й недооцінити рівень шуму.
    """
    t = tab[~tab['eps_free']].copy()
    if t.empty:
        return pd.DataFrame()
    t['eps_true_bin'] = t['eps_true'].round(2)
    best = t.groupby(['method', 'uid'])[metric].transform('max')
    t['loss'] = best - t[metric]
    t['eps_error'] = (t['eps_assumed'] - t['eps_true']).round(2)
    g = (t.groupby(['method', 'eps_error'])
         .agg(n=('loss', 'size'), mean_loss=('loss', 'mean'),
              median_loss=('loss', 'median'), std_loss=('loss', 'std'))
         .reset_index())
    return g.sort_values(['method', 'eps_error'])
