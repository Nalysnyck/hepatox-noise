"""Базові методи оцінювання шуму розмітки — те, з чим слід порівнювати.

Навіщо. Робота пропонує метамодель, навчену на поведінці ансамблю, і показує
її показники. Але показник сам собою нічого не стверджує: MAE 0,045 добра чи
погана величина лише порівняно з тим, що дає простіше рішення. Рецензія
вимагає такого порівняння, і вимагає справедливо: без нього не видно, чи
ансамбль із п'яти моделей узагалі потрібен.

Чотири орієнтири, від найдешевшого до найближчого за задумом.

1. **Медіана навчальних рівнів.** Нічого не читає з даних, крім навчальної
   вибірки. Будь-який метод, що не перевершує медіани, не вартий обчислень.

2. **Cleanlab.** Промислове рішення для того самого завдання: оцінити частку
   хибних міток у наборі. `1 − overall_label_health_score` є прямою оцінкою
   рівня шуму, тому порівняння буквальне, без перетлумачень.

3. **Суміш двох гаусівських розподілів на втратах поза фолдою.** Класичний
   прийом: якщо частина міток хибна, розподіл втрат бімодальний, і вага
   компоненти високих втрат оцінює частку шуму. Компонентою високих втрат
   вважається та, чиє середнє більше; це правило треба назвати, бо саме воно
   робить оцінку визначеною.

4. **Одна базова модель замість ансамблю.** Та сама метамодель на ознаках
   однієї моделі. Відповідає на питання, чи платить ансамбль за себе.

Спільна частина для 2–4 — ймовірності поза фолдою. Їх обчислює **один**
випадковий ліс на фінгерпринтах, а не ансамбль із п'яти моделей, і це
навмисно: питання полягає в тому, що отримав би дослідник, застосувавши
готовий інструмент звичайним способом, а не в тому, що дає той самий
обчислювальний бюджет.

Усі методи працюють на тих самих копіях і за тими самими розбиттями, що й
метамодель; копії відтворюються з тих самих зерен, тому порівняння
виконується на тому самому шумі, а не на новому.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

from ..core import Cfg, Paths
from ..data.bundle import load_bundle
from ..noise.inject import NoisySpec, make_noisy

#: Межа ймовірності, щоб логарифм втрат не ставав нескінченним.
EPS_CLIP = 1e-6


def oof_probabilities(X: np.ndarray, y: np.ndarray, seed: int = 0,
                      n_folds: int = 5) -> np.ndarray:
    """Ймовірності поза фолдою від одного випадкового лісу.

    Поза фолдою — не для економії, а тому що на своїх же навчальних прикладах
    ліс дає майже нульові втрати незалежно від того, хибна мітка чи ні, і
    бімодальності, на якій тримаються методи 2 і 3, не було б видно.
    """
    out = np.zeros(len(y), dtype=float)
    cv = StratifiedKFold(n_splits=min(n_folds, int(np.bincount(y).min())),
                         shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y):
        m = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                   random_state=seed, min_samples_leaf=2)
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return np.clip(out, EPS_CLIP, 1 - EPS_CLIP)


def cleanlab_estimate(y: np.ndarray, p1: np.ndarray) -> dict[str, float]:
    """Оцінка рівня шуму за Cleanlab.

    `overall_label_health_score` — частка міток, які Cleanlab вважає
    правильними, тому її доповнення є оцінкою рівня шуму. Повертається також
    частка позначених як підозрілі: це інша величина (вона залежить від
    порога), і подавати її як оцінку рівня шуму було б підміною.
    """
    from cleanlab.dataset import overall_label_health_score
    from cleanlab.filter import find_label_issues

    probs = np.column_stack([1.0 - p1, p1])
    health = float(overall_label_health_score(y, probs, verbose=False))
    # n_jobs=1 обов'язково: типово `find_label_issues` розгалужується через
    # multiprocessing, а той переімпортує `__main__`. Викликаний зі скрипта
    # без охоронного `if __name__`, він рекурсивно породжує процеси, доки
    # система не відмовить. Виграшу від розгалуження тут немає: набір має
    # кількасот рядків.
    issues = find_label_issues(y, probs, return_indices_ranked_by=None, n_jobs=1)
    return {'eps_hat': 1.0 - health,
            'health': health,
            'flagged_share': float(np.mean(issues))}


def gmm_estimate(y: np.ndarray, p1: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Оцінка рівня шуму як ваги компоненти високих втрат.

    Правило визначення компоненти: з двох компонент шумовою вважається та,
    чиє середнє логарифмічних втрат **більше**. Без цього правила оцінка не
    визначена, бо нумерація компонент у `GaussianMixture` довільна.
    """
    loss = -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
    v = loss.reshape(-1, 1)
    g = GaussianMixture(n_components=2, random_state=seed, n_init=3).fit(v)
    hi = int(np.argmax(g.means_.ravel()))
    return {'eps_hat': float(g.weights_[hi]),
            'loss_mean_low': float(g.means_.ravel()[1 - hi]),
            'loss_mean_high': float(g.means_.ravel()[hi]),
            'separation': float(abs(np.diff(g.means_.ravel())[0])),
            'converged': bool(g.converged_)}


def run_copies(cfg: Cfg, paths: Paths, limit: int | None = None,
               seed: int = 0, progress=None) -> pd.DataFrame:
    """Прогін базових методів на всіх копіях, що є в мета-вибірці.

    Перебираються саме наявні копії, а не повна сітка: порівнювати треба на
    тому самому шумі, на якому вимірювалася метамодель (п. 4.2.3 — породжено
    52,8 % сітки).
    """
    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    noisy = meta[meta['noise_type'] != 'CLEAN'].copy()
    if limit:
        noisy = noisy.sample(n=min(limit, len(noisy)), random_state=seed)
    noisy = noisy.sort_values(['dataset', 'noise_type', 'eps_nominal', 'repeat'])

    rows: list[dict] = []
    for ds, part in noisy.groupby('dataset', sort=True):
        bundle = load_bundle(cfg, paths, str(ds))
        X = bundle.ecfp
        clusters = None
        if (part['noise_type'] == 'STRUCT').any():
            sc = cfg.noise['struct']
            clusters = bundle.clusters(sc['cluster_mode'],
                                       float(sc['butina_cutoff']),
                                       list(sc.get('cutoff_ladder', [])) or None,
                                       float(sc.get('target_coverage', 0.6)))
        for _, r in part.iterrows():
            t0 = time.time()
            spec = NoisySpec(dataset=str(ds), noise_type=str(r['noise_type']),
                             eps_nominal=float(r['eps_nominal']),
                             repeat=int(r['repeat']), seed=int(r['seed']),
                             params={'kappa': r['kappa']}
                             if pd.notna(r.get('kappa')) else {})
            copy_ = make_noisy(bundle, spec, clusters, dict(cfg['noise']))
            y = copy_.y_obs.astype(int)
            # Копія мусить відтворитися точно, інакше порівняння йде на
            # іншому шумі. Розбіжність — помилка, а не допустима дрібниця.
            eps_rebuilt = float(copy_.mask.mean())
            if abs(eps_rebuilt - float(r['eps_actual'])) > 1e-9:
                raise RuntimeError(
                    f'копія {spec.key} не відтворилася: {eps_rebuilt} '
                    f'замість {r["eps_actual"]}')

            p1 = oof_probabilities(X, y, seed=seed)
            cl = cleanlab_estimate(y, p1)
            gm = gmm_estimate(y, p1, seed=seed)
            rows.append({
                'uid': r['uid'], 'dataset': ds, 'noise_type': r['noise_type'],
                'eps_nominal': r['eps_nominal'], 'eps_actual': r['eps_actual'],
                'repeat': r['repeat'], 'n': int(len(y)),
                'cleanlab_eps_hat': cl['eps_hat'],
                'cleanlab_health': cl['health'],
                'cleanlab_flagged_share': cl['flagged_share'],
                'gmm_eps_hat': gm['eps_hat'],
                'gmm_separation': gm['separation'],
                'gmm_converged': gm['converged'],
                'elapsed_s': time.time() - t0,
            })
            if progress:
                progress(len(rows), len(noisy), spec.key)
    return pd.DataFrame(rows)


def score(d: pd.DataFrame, truth: str = 'eps_actual') -> pd.DataFrame:
    """Показники базових методів: MAE, зміщення, R², кореляція Спірмена.

    Одиниця усереднення — окрема зашумлена копія. Інтервалів і типу шуму ці
    методи не дають узагалі, тому у звідній таблиці відповідні клітинки
    позначаються як непридатні для порівняння, а не прочерком: прочерк
    читається як «погано», а правильне прочитання — «питання не має сенсу».
    """
    from scipy.stats import spearmanr

    rows = []
    for name, col in (('Cleanlab', 'cleanlab_eps_hat'),
                      ('Суміш двох гаусіан', 'gmm_eps_hat')):
        ok = d[[truth, col]].dropna()
        err = ok[col] - ok[truth]
        ss = float(((ok[truth] - ok[truth].mean()) ** 2).sum())
        rows.append({
            'метод': name, 'копій': int(len(ok)),
            'MAE': float(err.abs().mean()),
            'зміщення': float(err.mean()),
            'R2': float(1 - (err ** 2).sum() / ss) if ss > 0 else float('nan'),
            'спірмен': float(spearmanr(ok[truth], ok[col]).statistic),
        })
    return pd.DataFrame(rows)


def median_baseline(train_eps: np.ndarray, test_eps: np.ndarray) -> dict[str, float]:
    """Орієнтир «медіана навчальних рівнів»: нижня межа змістовності."""
    m = float(np.median(train_eps))
    err = test_eps - m
    ss = float(((test_eps - test_eps.mean()) ** 2).sum())
    return {'прогноз': m, 'MAE': float(np.abs(err).mean()),
            'зміщення': float(err.mean()),
            'R2': float(1 - (err ** 2).sum() / ss) if ss > 0 else float('nan')}


def write(cfg: Cfg, paths: Paths, limit: int | None = None,
          progress=None) -> Path:
    d = run_copies(cfg, paths, limit=limit, progress=progress)
    out = paths.reporting / 'baselines_raw.csv'
    d.to_csv(out, index=False)
    score(d).to_csv(paths.reporting / 'baselines_summary.csv', index=False)
    return out


# ------------------------------------------- парні різниці шумостійкого навчання

def paired_gains(paths: Paths, metric: str = 'auroc',
                 n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Парні різниці «метод + джерело ε» проти навчання без корекції.

    Навіщо парні, а не середні за групами. Копії набору різняться за
    складністю, і середнє по всіх копіях змішує різницю між методами з
    різницею між копіями. Парне порівняння на тій самій копії цю складову
    знімає: для кожної копії беремо різницю показника, і лише потім
    усереднюємо.

    Довірчий інтервал — бутстреп **за наборами**, а не за копіями. Копії
    одного базового набору сильно залежні (спільні сполуки, спільний
    еталонний профіль), тому ресемплінг за копіями дав би надто вузький
    інтервал, і мала різниця виглядала б значущою.

    Критерій знакових рангів Вілкоксона наведено як другу, незалежну від
    бутстрепу перевірку. Для варіантів, тотожних контролю (відсіювання й
    перезважування з джерелом `none` не змінюють моделі), усі різниці
    нульові, і p-значення не визначене — у таблиці це прочерк, а не одиниця.
    """
    from scipy.stats import wilcoxon

    d = pd.read_parquet(paths.reporting / 'robustness.parquet')
    base = d[d['method'] == 'plain'].set_index('uid')[metric]
    rng = np.random.default_rng(seed)

    rows = []
    for (m, src), g in d[d['method'] != 'plain'].groupby(['method', 'eps_source']):
        g = g.set_index('uid')
        common = g.index.intersection(base.index)
        diff = (g.loc[common, metric] - base.loc[common]).dropna()
        if len(diff) < 5:
            continue
        ds = g.loc[common, 'dataset'].reindex(diff.index)
        groups = sorted(set(ds))
        parts = {p: diff[ds == p].to_numpy() for p in groups}
        bs = [float(np.mean(np.concatenate(
            [parts[p] for p in rng.choice(groups, size=len(groups), replace=True)]
        ))) for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [5, 95])
        if np.allclose(diff.to_numpy(), 0.0):
            pv = float('nan')
        else:
            try:
                pv = float(wilcoxon(diff).pvalue)
            except Exception:
                pv = float('nan')
        rows.append({'метод': m, 'джерело': src, 'копій': int(len(diff)),
                     'наборів': len(groups), 'різниця': float(diff.mean()),
                     'ДІ_нижня': float(lo), 'ДІ_верхня': float(hi), 'p': pv,
                     'частка_покращень': float((diff > 0).mean())})
    return pd.DataFrame(rows).sort_values('різниця', ascending=False)


def write_paired(paths: Paths) -> Path:
    out = paths.reporting / 'robustness_paired.csv'
    paired_gains(paths).to_csv(out, index=False)
    return out


def median_by_splits(cfg: Cfg, paths: Paths, scheme: str = 'lodo_oe') -> dict:
    """Орієнтир «медіана навчальних рівнів» за тими самими розбиттями.

    Це нижня межа змістовності: метод, що не перевершує медіани навчальних
    рівнів шуму, не вартий обчислень. Медіана береться на навчальній частині
    кожного розбиття окремо, а не на всій вибірці, інакше орієнтир бачив би
    відкладений набір.
    """
    from ..evaluation import schemes as spm

    meta = pd.read_parquet(paths.model_input / 'meta_all.parquet')
    nz = meta[meta['noise_type'] != 'CLEAN'].reset_index(drop=True)
    ov = spm.load_overlap(paths, sorted(nz['dataset'].unique()), cfg=cfg)
    sp = spm.splits(nz, scheme, overlap=ov)

    errs, truth = [], []
    for s in sp:
        tr = nz.loc[s['train_mask'], 'eps_actual'].to_numpy()
        te = nz.loc[s['test_mask'], 'eps_actual'].to_numpy()
        errs.append(te - float(np.median(tr)))
        truth.append(te)
    e = np.concatenate(errs)
    y = np.concatenate(truth)
    ss = float(((y - y.mean()) ** 2).sum())
    return {'метод': 'Медіана навчальних рівнів', 'копій': int(len(y)),
            'MAE': float(np.abs(e).mean()), 'зміщення': float(e.mean()),
            'R2': float(1 - (e ** 2).sum() / ss) if ss else float('nan'),
            'спірмен': 0.0}


def comparison(cfg: Cfg, paths: Paths) -> pd.DataFrame:
    """Зведена таблиця: базові методи поряд із метамоделлю.

    Метамодель береться з прогону основної схеми, базові методи — з того
    самого набору копій. Стовпці, яких метод не дає взагалі (інтервал,
    механізм), позначаються як непридатні для порівняння, а не прочерком:
    прочерк читається як «погано», а правильне прочитання — «питання до
    цього методу не ставиться».
    """
    d = pd.read_csv(paths.reporting / 'baselines_raw.csv')
    rows = score(d).to_dict('records')
    rows.append(median_by_splits(cfg, paths))

    f = paths.reporting / 'scheme_lodo_oe_per_split.csv'
    if f.exists():
        m = pd.read_csv(f)
        q = m[m['arch'] == 'cqrf']
        if len(q):
            rows.append({'метод': 'Метамодель (ця робота)',
                         'копій': int(len(d)),
                         'MAE': float(q['mae'].mean()),
                         'зміщення': float(q['bias'].mean()),
                         'R2': float(q['r2'].mean()),
                         'спірмен': float('nan')})
    out = pd.DataFrame(rows)
    # Прив'язка за назвою, а не за позицією: сортування нижче змінює порядок
    # рядків, і позиційне призначення тихо переставило б відповіді.
    дає = {'Метамодель (ця робота)': ('так', 'так')}
    out['інтервал'] = [дає.get(m, ('ні', 'ні'))[0] for m in out['метод']]
    out['механізм'] = [дає.get(m, ('ні', 'ні'))[1] for m in out['метод']]
    return out.sort_values('MAE').reset_index(drop=True)


def write_comparison(cfg: Cfg, paths: Paths) -> Path:
    out = paths.reporting / 'baselines_comparison.csv'
    comparison(cfg, paths).to_csv(out, index=False)
    return out
