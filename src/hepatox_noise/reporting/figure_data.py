"""Числа рисунків розділу 4: одне джерело для застосунку й для записки.

Раніше ці перетворення жили в маршруті вебзастосунку, а записка мала власні
функції малювання з власним читанням тих самих файлів. Два шляхи від одного
артефакту до одного рисунка розходяться тихо: виправлення в одному місці не
доходить до другого, і помітити розбіжність нічим, бо обидва малюють
правдоподібно. Два такі розходження вже знайдено — дворівнева шапка
`robustness_summary.csv` і `eps_free` як ознака, а не рівень; обидва описано
нижче в коментарях до відповідних будівників.

Тому таблиця перетворюється тут, а малювання лишається тому, хто показує:
фронтенд малює SVG, `thesis_figures` — PNG для записки. Числа в них однакові
за побудовою.
"""
from __future__ import annotations

from typing import Any, Callable

from hepatox_noise.core import Paths

#: Основна схема перевірки. Одне місце на весь звітний шар: рисунок і
#: таблиця тієї самої величини не мають права брати різні схеми — так уже
#: сталося з якістю діагностики окремої мітки (див. `_f_instance_quality`).
MAIN_SCHEME = 'lodo_oe'

#: Архітектура метамоделі, обрана за результатами порівняння.
MAIN_ARCH = 'cqrf'

#: Рисунок -> (заголовок, файл артефакту, номер у записці).
#:
#: Номер у застосунку не показується: нумерація належить записці, а не
#: програмі, і на екрані вона лише збиває — користувач застосунку записки
#: перед собою не має. Але зв'язок треба десь тримати, інакше при наступній
#: зміні графіка стане незрозуміло, який рисунок у тексті він заміняє; тому
#: номер лишається полем даних.
FIGURES: dict[str, tuple[str, str, str]] = {
    'overlap': ('Overlap of the base datasets by canonical structure',
                'overlap_matrix.csv', '4.1'),
    'schemes': ('Meta-model metrics by validation scheme', 'lodo_metrics.csv',
                '4.2'),
    'group_curve': ('Learning curve by number of independent datasets',
                    'group_curve.csv', '4.3'),
    'type_confusion': ('Confusion matrix of the noise-type classifier',
                       'lodo_predictions.parquet', '4.4'),
    'shap_eps': ('Feature contribution to the noise-level estimate',
                 'shap_eps_importance.csv', '4.5'),
    'shap_type': ('Feature contribution to type classification',
                  'shap_type_importance.csv', '4.6'),
    'instance_quality': ('Per-label diagnosis quality by mechanism and level',
                         'instance_auroc.csv', '4.7'),
    'conformal_variants': ('Coverage and set size across calibration variants',
                           'conformal_comparison.parquet', '4.8'),
    # Без номера: чутливості до заданого рівня в записці немає, вона лишається
    # оглядом у застосунку. Номер тут означає «цей рисунок стоїть у тексті», і
    # вигадувати його для графіка, якого в тексті немає, означало б збити
    # відповідність, заради якої номер і тримається.
    'conformal': ('Coverage against the assumed noise level',
                  'conformal_sensitivity.csv', ''),
    'robustness': ('AUROC gain by correction method and noise-level source',
                   'robustness_summary.csv', '4.9'),
    'surface': ('Quality surface against true and assumed noise level',
                'surface_raw.csv', '4.10'),
    'dataset_estimates': ('Noise-level estimates with intervals per dataset',
                          '09_runs/*/summary.json', '4.11'),
}


def _clean(obj: Any) -> Any:
    """NaN у JSON неприпустимий; порожнє поле читається однозначно."""
    import math

    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else round(obj, 6)
    return obj


# --------------------------------------------------------------- будівники

def _f_overlap(df) -> dict:
    names = df.columns[1:].tolist()
    idx = df[df.columns[0]].astype(str).tolist()
    return {'kind': 'matrix', 'rows': idx, 'cols': names, 'unit': '%',
            'values': [[float(df.iloc[i, j + 1]) * 100 for j in range(len(names))]
                       for i in range(len(idx))],
            'note': 'share of the smaller dataset that the two share'}


def _chosen_arch(paths: Paths) -> str | None:
    """Яку архітектуру закріплено за поточною моделлю.

    Береться з `meta_targets.json`, а не з конфігурації: конфігурація каже, що
    пропонується зараз, а записаний артефакт — що справді навчено. Коли вони
    розходяться, правдою для рисунка є друге.
    """
    import json

    f = paths.reporting / 'meta_targets.json'
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding='utf-8')).get('arch')
    except (json.JSONDecodeError, OSError):
        return None


def _f_schemes(df, paths: Paths) -> dict:
    """Показники архітектур за кожною наявною схемою, з цільовими лініями."""
    from hepatox_noise.evaluation.metrics import TARGETS

    metrics = ['mae', 'r2', 'picp']
    g = (df[df['arch'] != 'type_clf']
         .groupby(['scheme', 'arch'])[metrics].mean().reset_index())
    return {'kind': 'grouped_bars',
            'chosen': _chosen_arch(paths),
            'schemes': sorted(g['scheme'].unique().tolist()),
            'series': sorted(g['arch'].unique().tolist()),
            'metrics': metrics,
            # Ціль буває діапазоном (PICP), тому форма однакова для всіх:
            # операція і значення — малює фронтенд лінією або смугою.
            'targets': {k: {'op': op,
                            'value': list(v) if isinstance(v, tuple) else v}
                        for k, (op, v) in TARGETS.items() if k in metrics},
            'rows': _clean(g.to_dict('records'))}


def _f_group_curve(df) -> dict:
    """Крива навчання за кількістю незалежних наборів у навчанні.

    Усереднюється спершу всередині відкладеного набору, і лише потім по
    наборах. Плаский середній по рядках тут неправильний, бо повтори
    нерівномірні: за k=7 клінічні шарди мають по п'ять повторів, а решта по
    одному, тож плаский середній зважує криву на користь клінічних і дає
    0,626 замість 0,739 — на вигляд це читається як падіння якості від
    додавання даних, якого насправді немає.

    Значення k, за яких представлено не всі відкладені набори, відкидаються
    зовсім: за k=8 їх лишається три з дев'яти, і таке середнє порівнювати з
    рештою кривої не можна. Скільки відкинуто, повертається полем `dropped`,
    щоб підпис міг це сказати, а не промовчати.
    """
    per = (df.groupby(['k_groups', 'held_out'])[['mae', 'r2', 'picp']]
           .mean().reset_index())
    full = int(per.groupby('k_groups')['held_out'].nunique().max())
    counts = per.groupby('k_groups')['held_out'].nunique()
    keep = [k for k, c in counts.items() if c == full]
    dropped = [{'k': int(k), 'datasets': int(c), 'of': full}
               for k, c in counts.items() if c != full]
    d = per[per['k_groups'].isin(keep)]
    g = d.groupby('k_groups').agg(
        mae=('mae', 'mean'), mae_lo=('mae', lambda s: s.quantile(0.1)),
        mae_hi=('mae', lambda s: s.quantile(0.9)),
        r2=('r2', 'mean'), picp=('picp', 'mean'),
        n=('mae', 'size')).reset_index()
    return {'kind': 'line_band', 'x': 'k_groups',
            'x_label': 'independent datasets in training',
            'dropped': _clean(dropped), 'datasets': full,
            'rows': _clean(g.to_dict('records'))}


def _f_type_confusion(df) -> dict:
    """Матриця плутанини класифікатора механізму шуму.

    Джерело — `lodo_predictions.parquet`, прогнози дослідницького прогону, а
    не `evaluation_predictions.parquet`, який пише перевірка з вебзастосунку.
    Обидва мають однакові стовпці й обидва дають правдоподібну матрицю, тому
    підміна проходить непомітно: різниця була в чотирьох похибках зі 199, і
    саме вона розвела рисунок із числами в тексті записки.

    Таблиця містить кілька схем перевірки; усереднювати по них не можна, бо
    вони вимірюють різні протоколи. Береться найсуворіша наявна (ADR-0004).
    """
    if 'scheme' in df.columns and len(df):
        have = set(df['scheme'])
        pick = next((x for x in ('lodo_oe', 'losfo', 'lodo') if x in have), None)
        if pick:
            df = df[df['scheme'] == pick]
    t = df[df['arch'] == 'type_clf'].dropna(subset=['type_pred'])
    if not len(t):
        return {'kind': 'matrix', 'rows': [], 'cols': [], 'values': []}
    labels = sorted(set(t['noise_type']) | set(t['type_pred']))
    counts = [[int(((t['noise_type'] == a) & (t['type_pred'] == b)).sum())
               for b in labels] for a in labels]
    totals = [sum(r) or 1 for r in counts]
    return {'kind': 'matrix', 'rows': labels, 'cols': labels, 'unit': '%',
            'counts': counts,
            'values': [[100 * c / totals[i] for c in row]
                       for i, row in enumerate(counts)],
            'note': 'rows are the injected mechanism, columns the predicted one; '
                    'each row sums to 100 %'}


def _f_importance(df, top: int = 15) -> dict:
    col = 'mean_abs_shap'
    d = df.sort_values(col, ascending=False).head(top)
    return {'kind': 'bars_h',
            'rows': _clean([{'label': str(r['feature']), 'value': float(r[col])}
                            for _, r in d.iterrows()]),
            'value_label': 'mean |SHAP|'}


def _f_instance_quality(df) -> dict:
    """Якість діагностики окремої мітки за механізмом і рівнем шуму.

    Дві поправки проти першої версії, кожна з причини.

    **Фільтр за схемою.** Раніше рисунок усереднював усі три схеми перевірки
    разом, а таблиця тієї самої величини брала лише основну. Числа розійшлися
    видимо: за ε = 0,20 таблиця давала 0,834, а рисунок — 0,797, бо в
    середнє входила схема losfo, де показник значно нижчий. Рисунок і таблиця
    мусять показувати ту саму величину, інакше одне з двох чисел хибне, а яке
    саме — з тексту не видно.

    **Групування за заданим рівнем, а не за кошиком 0,05.** Округлення до
    кошика 0,05 клало рівень 0,02 у кошик із підписом 0, а 0,48 — у кошик
    0,50. На осі з'являлися рівні, яких не вносили, і точка 0 читалася як
    «шуму не внесено», хоч за відсутності внесених помилок AUROC щодо маски з
    одним класом не визначений узагалі. Тепер точки стоять на заданих рівнях
    сітки, і їх стільно, скільки рівнів у сітці.
    """
    d = df.dropna(subset=['instance_auroc']).copy()
    if 'scheme' in d.columns:
        d = d[d['scheme'] == MAIN_SCHEME]
    d['level'] = d['eps'].round(2)
    g = (d.groupby(['noise_type', 'level'])['instance_auroc']
         .agg(['mean', 'size']).reset_index()
         .rename(columns={'mean': 'auroc', 'size': 'n'}))
    return {'kind': 'lines', 'x': 'level', 'y': 'auroc', 'series': 'noise_type',
            'x_label': 'injected noise level ε', 'y_label': 'AUROC per label',
            'series_order': sorted(g['noise_type'].unique().tolist()),
            'rows': _clean(g.to_dict('records'))}


def _f_conformal(df) -> dict:
    d = df.dropna(subset=['coverage_obs']).copy()
    d['bin'] = (d['eps_plugin'] / 0.05).round() * 0.05
    g = d.groupby('bin').agg(coverage=('coverage_obs', 'mean'),
                             target=('coverage_true', 'mean'),
                             set_size=('avg_set_size', 'mean'),
                             empty=('empty_rate', 'mean'),
                             n=('coverage_obs', 'size')).reset_index()
    return {'kind': 'coverage', 'x_label': 'assumed noise level ε',
            'rows': _clean(g.to_dict('records'))}


def _f_conformal_variants(df) -> dict:
    """Шість варіантів калібрування: покриття щодо істинних міток і розмір.

    Саме цей рисунок стоїть у записці під номером 4.8 і поряд із табл. 4.9.
    Сусідній `_f_conformal` відповідає на інше питання — як покриття залежить
    від заданого рівня шуму, — і сплутати їх легко, бо обидва про покриття.
    """
    g = (df.groupby('name')
         .agg(coverage=('coverage_true', 'mean'),
              set_size=('avg_set_size', 'mean'),
              empty=('empty_rate', 'mean'),
              n=('coverage_true', 'size'))
         .reset_index().sort_values('coverage'))
    nominal = 1.0 - float(df['alpha_nominal'].iloc[0])
    rows = [{'variant': str(r['name']), 'coverage': float(r['coverage']),
             'gap': float(r['coverage']) - nominal,
             'set_size': float(r['set_size']), 'empty': float(r['empty']),
             'n': int(r['n'])} for _, r in g.iterrows()]
    return {'kind': 'variants', 'nominal': nominal,
            'coverage_label': 'покриття щодо істинних міток',
            'rows': _clean(rows)}


def _f_robustness(df) -> dict:
    """Приріст AUROC відносно навчання без корекції.

    Файл записано з дворівневою шапкою, тож перший рядок таблиці — це підпис
    «mean / std», а не дані. Його треба прибрати, інакше всі числа читаються
    як рядки і графік виходить порожнім.
    """
    import pandas as pd

    d = df[df['method'].notna()].copy()
    d['auroc'] = pd.to_numeric(d['auroc'], errors='coerce')
    d['auroc_sd'] = pd.to_numeric(d.get('auroc.1'), errors='coerce')
    d = d.dropna(subset=['auroc'])
    base = d[d['method'] == 'plain']['auroc']
    ref = float(base.mean()) if len(base) else float(d['auroc'].mean())
    rows = [{'method': str(r['method']), 'source': str(r['eps_source']),
             'auroc': float(r['auroc']),
             'sd': None if pd.isna(r['auroc_sd']) else float(r['auroc_sd']),
             'gain': float(r['auroc']) - ref}
            for _, r in d.iterrows()]
    return {'kind': 'grouped_bars_signed', 'baseline': ref,
            'baseline_label': 'plain, no correction',
            'value_label': 'AUROC minus the uncorrected baseline',
            'series_order': sorted({r['source'] for r in rows}),
            'group_order': sorted({r['method'] for r in rows}),
            'rows': _clean(rows)}


def _f_surface(df) -> dict:
    """Поверхня якості: справжній рівень шуму проти заданого методу корекції.

    `eps_free` — не значення, а ознака прогону «без заданого рівня»; справжній
    рівень лежить у `eps_true`. Переплутати їх означає побудувати поверхню з
    одного рядка, що й було видно з першої спроби.
    """
    d = df[df['eps_assumed'].notna() & df['eps_true'].notna()
           & df['auroc'].notna()].copy()
    d['true_bin'] = (d['eps_true'] / 0.05).round() * 0.05
    g = d.groupby(['method', 'true_bin', 'eps_assumed'])['auroc'].mean().reset_index()
    methods = sorted(g['method'].unique().tolist())
    true_vals = sorted(g['true_bin'].unique().tolist())
    assumed = sorted(g['eps_assumed'].unique().tolist())
    panels = []
    for m in methods:
        sub = g[g['method'] == m]
        lookup = {(round(r['true_bin'], 3), round(r['eps_assumed'], 3)):
                  float(r['auroc']) for _, r in sub.iterrows()}
        panels.append({'method': m,
                       'values': [[lookup.get((round(t, 3), round(a, 3)))
                                   for a in assumed] for t in true_vals]})
    return {'kind': 'surface', 'rows': [round(v, 3) for v in true_vals],
            'cols': [round(v, 3) for v in assumed], 'panels': _clean(panels),
            'row_label': 'true ε', 'col_label': 'assumed ε', 'unit': 'AUROC'}


def _f_dataset_estimates(_df, paths: Paths) -> dict:
    """Оцінка рівня шуму з інтервалом для кожного продіагностованого набору.

    Джерело — підсумки прогонів діагностики в шарі 09_runs, бо саме діагностика
    відповідає на це питання для набору, як він є. Два простіші джерела не
    підходять, і обидва перевірено:

    *Прогнози перевірки* усереднюють ε̂ по сітці внесених рівнів — виходить
    середнє сітки (0,15-0,24), а не оцінка набору.

    *Чистий мета-приклад* дає однакове число для всіх наборів, і це не збіг:
    ознаки нормуються на базовий профіль z₀, а для чистого прикладу його
    профіль і є z₀, тож усі відносні ознаки дорівнюють нулю. Вхід однаковий —
    відповідь однакова. Саме цю вади й обходить двоетапна процедура п. 2.3.6,
    оцінюючи z₀ ітеративно; тому бралися б її результати, а не ці.
    """
    import json

    runs = paths.runs
    rows: list[dict] = []
    if runs.exists():
        for d in sorted(runs.iterdir(), reverse=True):
            sp = d / 'summary.json'
            if 'diagnose' not in d.name or not sp.exists():
                continue
            try:
                js = json.loads(sp.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError):
                continue
            pr = js.get('prediction') or {}
            if pr.get('eps_hat') is None:
                continue
            rows.append({'dataset': str(js.get('dataset') or d.name),
                         'run_id': str(js.get('run_id') or d.name),
                         'eps_hat': float(pr['eps_hat']),
                         'eps_lo': float(pr.get('eps_lo') or 0.0),
                         'eps_hi': float(pr.get('eps_hi') or 0.0),
                         'type_pred': str(pr.get('type_pred') or '—'),
                         'n': int(js.get('n') or 0)})
    if not rows:
        raise ValueError('no dataset has been diagnosed yet, so there is '
                         'nothing to place on this figure')
    # Один набір міг діагностуватися кілька разів — лишаємо найсвіжіший.
    seen: dict[str, dict] = {}
    for r in rows:
        seen.setdefault(r['dataset'], r)
    out = sorted(seen.values(), key=lambda r: -r['eps_hat'])
    return {'kind': 'dots_ci',
            'x_label': 'estimated share of wrong labels ε̂',
            'rows': _clean(out)}


BUILDERS = {
    'overlap': _f_overlap, 'schemes': _f_schemes, 'group_curve': _f_group_curve,
    'type_confusion': _f_type_confusion,
    'shap_eps': _f_importance, 'shap_type': _f_importance,
    'instance_quality': _f_instance_quality, 'conformal': _f_conformal,
    'conformal_variants': _f_conformal_variants,
    'robustness': _f_robustness, 'surface': _f_surface,
    'dataset_estimates': _f_dataset_estimates,
}



def source_path(paths: Paths, src: str):
    """Шлях артефакту; назва з `../` або `09_runs/` вказує на інший шар."""
    return (paths.reporting / src).resolve()


def read_source(paths: Paths, name: str):
    """Таблиця артефакту або `None`, якщо файла немає."""
    import pandas as pd

    p = source_path(paths, name)
    if not p.exists():
        return None
    return pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)


#: Рисунки, джерело яких не таблиця шару 07_reporting.
#: Рисунки, яким потрібні не лише рядки таблиці, а й шляхи до інших шарів.
NEEDS_PATHS = {'dataset_estimates', 'schemes'}

#: Рисунки, джерело яких не таблиця шару 07_reporting.
SPECIAL = {'dataset_estimates'}


def available(paths: Paths, figure_id: str) -> bool:
    if figure_id == 'dataset_estimates':
        return any(paths.runs.glob('*diagnose*/summary.json'))
    return source_path(paths, FIGURES[figure_id][1]).exists()


def build(paths: Paths, figure_id: str) -> dict:
    """Дані одного рисунка. `KeyError`, `ValueError` — артефакт не підходить."""
    if figure_id in SPECIAL:
        return BUILDERS[figure_id](None, paths)
    df = read_source(paths, FIGURES[figure_id][1])
    if df is None or not len(df):
        raise FileNotFoundError(FIGURES[figure_id][1])
    if figure_id in NEEDS_PATHS:
        return BUILDERS[figure_id](df, paths)
    return BUILDERS[figure_id](df)
