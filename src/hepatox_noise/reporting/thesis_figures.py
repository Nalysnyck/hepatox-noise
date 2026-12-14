"""Рисунки розділу 4 записки: PNG із тих самих чисел, що й графіки застосунку.

Числа бере `figure_data`, той самий модуль, з якого їх віддає вебзастосунок.
Тут лишається тільки малювання, бо носії різні: на екрані SVG із підказками й
таблицею поряд, у записці — нерухомий растр із підписом під ним. Спільне
джерело означає, що рисунок у тексті не може розійтися з тим, що показує
програма: розійтися нема де.

Палітра — та сама, що в застосунку, і вона не на око: вісім відтінків пройшли
перевірку на смугу світлості, поріг насиченості, контраст до тла та
розрізненність сусідніх пар для трьох типів дальтонізму. Міняти окремий колір
не можна — лише переганяти весь набір через ту саму перевірку.

Імена файлів збережено ті, що вже стоять у тексті записки (`overlap_matrix`,
`validation_schemes` тощо), тож перезбирання не потребує правок у розмітці.
"""
from __future__ import annotations

from pathlib import Path

from ..core import Paths
from .figure_data import FIGURES, available, build

#: Категорійна палітра, у фіксованому порядку. Дев'ятого кольору не буває:
#: дев'ятий ряд згортається в «інше» або розходиться на окремі панелі.
SERIES = ['#2a78d6', '#d95926', '#199e70', '#c98500',
          '#d55181', '#008300', '#4a3aa7', '#d03b3b']

#: Послідовна шкала — один відтінок, від світлого до темного. Веселки немає
#: навмисно: вона робить величину нечитною, бо хибно підказує межі там, де
#: змінюється тон.
SEQ = ['#f2f7fd', '#dceaf8', '#bcd8f2', '#93c0e8', '#6aa5dc',
       '#4489ce', '#2a78d6', '#1f5aa3', '#163f73']

INK = '#1c1d20'
MUTED = '#6b6f76'
GRID = '#e3e5e9'
SURFACE = '#ffffff'

#: Рисунок -> ім'я файлу, під яким він стоїть у записці.
NAMES = {
    'overlap': 'overlap_matrix', 'schemes': 'validation_schemes',
    'group_curve': 'group_curve', 'type_confusion': 'type_confusion',
    'shap_eps': 'shap_eps', 'shap_type': 'shap_type',
    'instance_quality': 'instance_auroc',
    'conformal_variants': 'conformal_coverage',
    'robustness': 'robustness_gain', 'surface': 'surface_heatmap',
    'dataset_estimates': 'real_datasets_eps',
}

#: Підписи осей і рядів українською. У `figure_data` вони англійською, бо той
#: модуль годує ще й застосунок; перекладати на місці малювання дешевше, ніж
#: тягти дві мови крізь увесь шлях даних.
UK = {
    'mae': 'MAE', 'r2': 'R²', 'picp': 'PICP',
    'CLEAN': 'без шуму', 'SYM': 'симетричний', 'ASYM': 'спрямований',
    'STRUCT': 'структурований', 'IDN': 'залежний від прикладу',
    'plain': 'без корекції', 'forward': 'пряма корекція', 'gce': 'GCE',
    'prune': 'відсів', 'reweight': 'перезважування', 'smooth': 'згладжування',
    'none': 'не задано', 'oracle': 'істинний', 'estimated': 'оцінений',
    'default10': 'стале 0,10', 'default20': 'стале 0,20',
}


#: Варіанти калібрування (рис. 4.8). Окремо від `UK`, бо ключ `oracle` там уже
#: зайнятий джерелом рівня шуму на рис. 4.9 і означає інше: там це «істинний
#: рівень», тут — «оракульний варіант калібрування». Один словник на обидва
#: випадки мовчки підмінював би підпис у тому рисунку, що зібрано другим.
VARIANTS = {
    'oracle': 'оракул', 'oracle_eps': 'оракул за рівнем шуму',
    'proposed': 'запропонований (ε̂)', 'naive': 'наївний',
    'conservative': 'консервативний (ε̂hi)',
    'noise_aware': 'шумоусвідомлений показник',
}


def _uk(s, table=None) -> str:
    return (table or UK).get(str(s), str(s))


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
        'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'axes.edgecolor': GRID, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'axes.axisbelow': True, 'lines.linewidth': 1.6,
        'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
        'legend.frameon': False,
    })
    return plt


def _comma(ax, axis='both'):
    """Десятковий роздільник — кома: записка українською.

    Робиться тут, а не глобально через локаль: локаль машини, де збирають
    записку, невідома, і покладатися на неї означає отримати крапки або коми
    залежно від того, хто запускає.
    """
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
    if axis in ('both', 'x'):
        ax.xaxis.set_major_formatter(f)
    if axis in ('both', 'y'):
        ax.yaxis.set_major_formatter(f)


def _despine(ax, keep=('left', 'bottom')):
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(side in keep)


def _ramp():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('seq', SEQ)


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------- рисунки

def _draw_matrix(plt, d: dict, fmt: str, cbar_label: str | None,
                 mask_diagonal: bool = False) -> object:
    """Спільне малювання для 4.1 і 4.4: обидва — квадратні матриці часток.

    `mask_diagonal` — для матриці перетину. Набір перетинається сам із собою
    на 100 %, і ця сотня розтягує шкалу так, що всі справжні значення (0-48)
    опиняються у двох найсвітліших сходинках і стають нерозрізненними. Для
    матриці плутанини навпаки: там діагональ і є те, заради чого рисунок, тож
    вона лишається.
    """
    import numpy as np

    rows, cols = d['rows'], d['cols']
    v = np.array(d['values'], dtype=float)
    n = len(cols)
    scale = v.copy()
    if mask_diagonal:
        np.fill_diagonal(scale, np.nan)
    fig, ax = plt.subplots(figsize=(0.62 * n + 2.2, 0.52 * len(rows) + 1.8))
    top = max(1e-9, float(np.nanmax(scale)))
    cmap = _ramp()
    if mask_diagonal:
        # Діагональ виводиться поза шкалою, сірим: інакше вона фарбується в
        # той самий тон, що й найбільше справжнє значення, і два різні числа
        # стають однакового кольору.
        cmap = cmap.copy()
        cmap.set_bad(GRID)
    im = ax.imshow(scale if mask_diagonal else v, cmap=cmap, vmin=0, vmax=top)
    ax.set_xticks(range(n), [_uk(c) for c in cols], rotation=45, ha='right')
    ax.set_yticks(range(len(rows)), [_uk(r) for r in rows])
    ax.grid(False)
    _despine(ax, keep=())
    # Проміжок у колір тла між плитками: без нього сусідні клітинки зливаються
    # в суцільну пляму і межі доводиться вгадувати.
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.tick_params(which='minor', length=0)
    ax.grid(which='minor', color=SURFACE, linewidth=2)
    hi = top * 0.6
    for i in range(len(rows)):
        for j in range(n):
            if np.isnan(v[i, j]):
                continue
            ax.text(j, i, fmt.format(v[i, j]), ha='center', va='center',
                    fontsize=7.5, color=SURFACE if v[i, j] > hi else INK)
    if cbar_label:
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cb.set_label(cbar_label)
        cb.outline.set_visible(False)
    return fig


def f_overlap(plt, d):
    return _draw_matrix(plt, d, '{:.0f}', 'частка меншого набору, %',
                        mask_diagonal=True)


def f_type_confusion(plt, d):
    fig = _draw_matrix(plt, d, '{:.0f}', 'частка рядка, %')
    fig.axes[0].set_xlabel('передбачений механізм')
    fig.axes[0].set_ylabel('внесений механізм')
    return fig


def f_schemes(plt, d):
    """Показники архітектур по метриках; одна панель — одна метрика.

    Дві метрики на одній осі були б неправдою: MAE і R² живуть у різних
    шкалах, і спільна вісь підказувала б порівняння, якого немає. Тому панелі.
    """
    import numpy as np

    metrics, series, rows = d['metrics'], d['series'], d['rows']
    schemes = d['schemes']
    one = len(schemes) == 1
    fig, axes = plt.subplots(len(metrics), 1, figsize=(6.3, 1.9 * len(metrics)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(series))
    w = min(0.8 / max(len(schemes), 1), 0.3)
    for ax, m in zip(axes, metrics):
        for si, sc in enumerate(schemes):
            vals = [next((r[m] for r in rows
                          if r['scheme'] == sc and r['arch'] == a), np.nan)
                    for a in series]
            ax.bar(x + (si - (len(schemes) - 1) / 2) * w, vals, w * 0.88,
                   label=sc, color=SERIES[si], zorder=3)
        t = d['targets'].get(m)
        if t:
            val = t['value']
            if isinstance(val, list):
                ax.axhspan(val[0], val[1], color=GRID, zorder=1,
                           label='цільовий діапазон')
            else:
                ax.axhline(val, color=MUTED, ls='--', lw=1, zorder=2,
                           label='цільове значення')
            # Один ряд легенди не потребує: що таке стовпець, видно й так.
            # А от пунктир без підпису прочитати нічим, тому він підписаний
            # коло самої лінії, а не в легенді, яка б затуляла стовпці.
            if one:
                y = val[1] if isinstance(val, list) else val
                ax.annotate('ціль', xy=(1.0, y), xycoords=('axes fraction', 'data'),
                            xytext=(3, 0), textcoords='offset points',
                            va='center', fontsize=7.5, color=MUTED)
        ax.set_ylabel(UK.get(m, m))
        _despine(ax)
        _comma(ax, 'y')
        ax.xaxis.grid(False)
        ax.margins(x=0.06)
    # Обрану архітектуру видно з підпису, а не з кольору: колір тут належить
    # схемі перевірки, і фарбувати ним ще й вибір означало б дати одному
    # відтінку два значення.
    chosen = d.get('chosen')
    axes[-1].set_xticks(x, [f'{a}\n(обрана)' if a == chosen else a
                            for a in series], rotation=20, ha='right')
    axes[-1].set_xlabel(f'архітектура верхнього рівня, схема {schemes[0]}'
                        if one else 'архітектура верхнього рівня')
    if not one:
        axes[0].legend(ncol=len(schemes) + 1, loc='lower center',
                       bbox_to_anchor=(0.5, 1.02), fontsize=8)
    return fig


def f_group_curve(plt, d):
    rows = d['rows']
    x = [r['k_groups'] for r in rows]
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    ax.fill_between(x, [r['mae_lo'] for r in rows], [r['mae_hi'] for r in rows],
                    color=SERIES[0], alpha=0.16, lw=0,
                    label='10-й–90-й процентилі повторів')
    ax.plot(x, [r['mae'] for r in rows], color=SERIES[0], marker='o', ms=4.5,
            label='середнє MAE')
    ax.set_xlabel('кількість незалежних наборів у навчанні')
    ax.set_ylabel('MAE оцінювання рівня шуму')
    ax.set_xticks(x)
    ax.legend()
    _despine(ax)
    _comma(ax, 'y')
    ax.xaxis.grid(False)
    # Відкинуті значення k називаються прямо: мовчазний обрив кривої читався б
    # як «далі не рахували», а не як «далі середнє непорівнянне».
    for dd in (d.get('dropped') or []):
        ax.annotate(f"k={dd['k']} не показано: представлено {dd['datasets']} "
                    f"з {dd['of']} відкладених наборів",
                    xy=(0.5, -0.22), xycoords='axes fraction',
                    ha='center', va='top', fontsize=7.2, color=MUTED)
    return fig


def f_importance(plt, d):
    rows = list(reversed(d['rows']))
    fig, ax = plt.subplots(figsize=(6.3, 0.26 * len(rows) + 1.0))
    ax.barh([r['label'] for r in rows], [r['value'] for r in rows],
            height=0.62, color=SERIES[0], zorder=3)
    for i, r in enumerate(rows):
        ax.text(r['value'], i, f"  {r['value']:.4f}".replace('.', ','),
                va='center', fontsize=7.5, color=MUTED)
    ax.set_xlabel('середнє |SHAP|')
    _comma(ax, 'x')
    ax.yaxis.grid(False)
    _despine(ax)
    ax.margins(x=0.16)
    return fig


def f_instance_quality(plt, d):
    rows = d['rows']
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for i, s in enumerate(d['series_order']):
        # Ключ — номінальний рівень сітки (`level`), а не кошик шириною
        # 0,05, який раніше зводив ε = 0,02 і ε = 0 в одну точку.
        pts = sorted([r for r in rows if r['noise_type'] == s],
                     key=lambda r: r['level'])
        ax.plot([r['level'] for r in pts], [r['auroc'] for r in pts],
                color=SERIES[i], marker='o', ms=4, label=_uk(s))
    ax.axhline(0.5, color=MUTED, ls=':', lw=1)
    ax.text(ax.get_xlim()[1], 0.5, ' випадкове вгадування', va='center',
            fontsize=7.5, color=MUTED)
    ax.set_xlabel('внесений рівень шуму ε')
    ax.set_ylabel('AUROC на рівні окремої мітки')
    ax.legend(ncol=2)
    _despine(ax)
    _comma(ax)
    return fig


def f_conformal(plt, d):
    """Три величини різної шкали — три панелі зі спільною віссю рівня.

    Покриття (частка), розмір множини (штуки) і частка порожніх множин не
    лягають на одну вісь. Сумістити їх означало б поставити поруч числа, які
    не можна порівнювати, і підказати читачеві порівняння, якого немає.
    """
    rows = sorted(d['rows'], key=lambda r: r['bin'])
    x = [r['bin'] for r in rows]
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.3, 5.2), sharex=True)
    a1.plot(x, [r['coverage'] for r in rows], color=SERIES[0], marker='o', ms=4,
            label='фактичне покриття')
    a1.plot(x, [r['target'] for r in rows], color=MUTED, ls='--', lw=1,
            label='заявлене покриття')
    a1.set_ylabel('покриття')
    a1.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    a2.plot(x, [r['set_size'] for r in rows], color=SERIES[1], marker='o', ms=4)
    a2.set_ylabel('середній розмір\nмножини, класів')
    a3.plot(x, [r['empty'] for r in rows], color=SERIES[2], marker='s', ms=4)
    a3.set_ylabel('частка порожніх\nмножин')
    a3.set_ylim(bottom=0)
    a3.set_xlabel('заданий рівень шуму ε')
    for ax in (a1, a2, a3):
        _despine(ax)
        _comma(ax)
    return fig


def f_conformal_variants(plt, d):
    """Покриття і розмір множини для шести варіантів — дві панелі.

    Покриття лежить коло 0,9, розмір множини — коло 1,5. Спільна вісь звела б
    різницю в покритті, яка тут і є результатом (0,002 проти 0,104), до
    невидимої, тож величини розведено.
    """
    import numpy as np

    rows = d['rows']
    names = [_uk(r['variant'], VARIANTS) for r in rows]
    y = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 0.42 * len(rows) + 1.6),
                                 sharey=True)
    a1.barh(y, [r['coverage'] for r in rows], height=0.6, color=SERIES[0], zorder=3)
    a1.axvline(d['nominal'], color=MUTED, ls='--', lw=1, zorder=4,
               label=f"номінал {d['nominal']:.2f}".replace('.', ','))
    a1.set_xlabel(d['coverage_label'])
    a1.set_xlim(0.7, 1.0)
    a1.legend(loc='lower right', fontsize=7.5)
    # Той самий колір в обох панелях: ряд тут один — варіанти калібрування.
    # Другий відтінок читався б як другий ряд, якого немає.
    a2.barh(y, [r['set_size'] for r in rows], height=0.6, color=SERIES[0], zorder=3)
    a2.set_xlabel('середній розмір множини, класів')
    a2.set_xlim(left=1.0)
    for ax in (a1, a2):
        _despine(ax)
        _comma(ax, 'x')
        ax.yaxis.grid(False)
    a1.set_yticks(y, names)
    return fig


def f_robustness(plt, d):
    import numpy as np

    # Базовий метод сам і є нуль цієї шкали: його стовпець завжди нульової
    # висоти, і порожнє місце в ряду читається як брак даних. Він лишається
    # віссю відліку, підписаною на осі ординат.
    groups = [g for g in d['group_order'] if g != 'plain']
    series = d['series_order']
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    x = np.arange(len(groups))
    w = min(0.82 / max(len(series), 1), 0.3)
    for si, s in enumerate(series):
        vals = [next((r['gain'] for r in d['rows']
                      if r['method'] == g and r['source'] == s), np.nan)
                for g in groups]
        ax.bar(x + (si - (len(series) - 1) / 2) * w, vals, w * 0.86,
               label=_uk(s), color=SERIES[si], zorder=3)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, [_uk(g) for g in groups], rotation=20, ha='right')
    ax.set_ylabel('приріст AUROC відносно навчання без корекції')
    ax.legend(ncol=len(series), loc='upper center', bbox_to_anchor=(0.5, 1.18))
    _despine(ax)
    _comma(ax, 'y')
    ax.xaxis.grid(False)
    return fig


def f_surface(plt, d):
    import numpy as np

    panels, rows, cols = d['panels'], d['rows'], d['cols']
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.1 * n + 1.1, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    vals = np.array([[[np.nan if c is None else c for c in r]
                      for r in p['values']] for p in panels], dtype=float)
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    im = None
    for ax, p, v in zip(axes, panels, vals):
        im = ax.imshow(v, cmap=_ramp(), vmin=lo, vmax=hi, aspect='auto',
                       origin='lower')
        ax.set_title(_uk(p['method']))
        ax.set_xticks(range(0, len(cols), 2),
                      [f'{cols[i]:.2f}'.replace('.', ',')
                       for i in range(0, len(cols), 2)], rotation=90)
        ax.set_xlabel('заданий ε')
        ax.grid(False)
        _despine(ax, keep=())
    axes[0].set_yticks(range(len(rows)),
                       [f'{r:.2f}'.replace('.', ',') for r in rows])
    axes[0].set_ylabel('справжній ε')
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02)
    cb.set_label('AUROC')
    cb.outline.set_visible(False)
    _comma(cb.ax, 'y')
    return fig


def f_dataset_estimates(plt, d):
    rows = list(reversed(d['rows']))
    fig, ax = plt.subplots(figsize=(6.3, 0.42 * len(rows) + 0.95))
    for i, r in enumerate(rows):
        ax.plot([r['eps_lo'], r['eps_hi']], [i, i], color=SERIES[0], lw=2.4,
                alpha=0.35, solid_capstyle='round')
        ax.plot([r['eps_hat']], [i], marker='o', ms=7, color=SERIES[0],
                markeredgecolor=SURFACE, markeredgewidth=1.6)
        ax.text(r['eps_hi'], i, f"  {r['eps_hat']:.3f}".replace('.', ','),
                va='center', fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), [r['dataset'] for r in rows])
    ax.set_xlabel('оцінена частка хибних міток ε̂')
    ax.set_xlim(left=0)
    _comma(ax, 'x')
    ax.yaxis.grid(False)
    _despine(ax)
    ax.margins(x=0.12, y=0.22)
    return fig


DRAW = {
    'overlap': f_overlap, 'schemes': f_schemes, 'group_curve': f_group_curve,
    'type_confusion': f_type_confusion, 'shap_eps': f_importance,
    'shap_type': f_importance, 'instance_quality': f_instance_quality,
    'conformal_variants': f_conformal_variants,
    'robustness': f_robustness, 'surface': f_surface,
    'dataset_estimates': f_dataset_estimates,
}


def make_all(paths: Paths, out: Path | None = None) -> dict[str, Path | str]:
    """Перемальовує всі одинадцять. Значення — шлях або причина пропуску.

    Відсутній артефакт не є помилкою складання: частина таблиць постає лише
    після дослідницьких прогонів. Але й тихо лишати на диску старий PNG не
    можна — він виглядатиме свіжим. Тому причина повертається рядком, і той,
    хто збирає записку, бачить, який рисунок застарів.
    """
    plt = _style()
    d = out or (paths.reporting / 'figures')
    d.mkdir(parents=True, exist_ok=True)
    res: dict[str, Path | str] = {}
    for fid, (_title, src, num) in FIGURES.items():
        if fid not in NAMES:
            continue  # рисунок лише для застосунку: у записці номера не має
        if not available(paths, fid):
            res[fid] = f'рис. {num}: немає {src}'
            continue
        try:
            data = build(paths, fid)
        except (KeyError, ValueError, FileNotFoundError) as e:
            res[fid] = f'рис. {num}: {e}'
            continue
        res[fid] = _save(DRAW[fid](plt, data), d / f'{NAMES[fid]}.png')
    return res
