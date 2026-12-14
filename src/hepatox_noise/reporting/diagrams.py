"""Схеми архітектури для розділу 3 пояснювальної записки.

Схеми малюються кодом, а не в графічному редакторі, з однієї причини: вони
мають лишатися правдою. Склад шарів, модулі та контракти обміну (п. 2.4.1)
беруться з тих самих констант, що й сам конвеєр, тому схема не може тихо
розійтися з реалізацією.

Вивід — `data/07_reporting/figures/architecture_*.png`.
"""
from __future__ import annotations

from pathlib import Path

# Шари конвеєра: (назва, модулі, що робить, що лишає на диску).
# Порядок відповідає шаровій конвенції ADR-0001.
LAYERS: list[tuple[str, str, str, str]] = [
    ('Data Layer', 'data/',
     'стандартизація RDKit, дедуплікація за InChIKey,\n'
     'чотири представлення, каркасні фолди та шарди',
     '03_primary/prepared/*.parquet\n04_feature/*.npz'),
    ('Noise Injection Layer', 'noise/',
     'породження шуму за сіткою «рівень × тип»:\nSYM / ASYM / STRUCT / IDN',
     'experiments/ensemble/<uid>/spec.json'),
    ('Ensemble Layer', 'ensemble/',
     'перехресна валідація п\'яти моделей:\nRF, XGBoost, kNN(Танімото), D-MPNN, ChemBERTa',
     'oof.parquet\ntrajectories.npz\nmetrics.json'),
    ('Feature Extraction Layer', 'features/',
     'дев\'ять блоків поведінкових ознак,\nнормування відносно еталона z₀ (2.1)',
     '05_model_input/meta_<набір>.parquet'),
    ('Meta Layer', 'meta/, diagnose/,\nconformal/',
     'квантильна регресія, класифікація типу,\nSHAP, локалізація кластерів, калібрування',
     '06_models/*.joblib\n07_reporting/*'),
    ('Інтерфейс', 'webapp/, cli.py',
     'HTTP API, веб-застосунок, командний рядок',
     '—'),
]

# Контракти обміну між шарами (п. 2.4.1): підпис на стрілці.
CONTRACTS = [
    'таблиця сполук + каркасна фолда (Parquet)',
    'зашумлена копія + маска + метадані (JSON)',
    'матриця out-of-fold (Parquet) + траєкторії (NPZ)',
    'таблиця мета-прикладів: рядок = копія набору',
    'оцінка ε̂, інтервал, тип, рейтинг sᵢ',
]


def architecture_figure(out_dir: Path) -> Path:
    """Шарова архітектура програмного комплексу з контрактами обміну."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(LAYERS)
    box_h, gap = 1.0, 0.62
    fig_h = n * (box_h + gap) + 0.6
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, fig_h)
    ax.axis('off')

    colors = ['#dce8f5', '#e7f0dc', '#f6e7dc', '#efdcee', '#dceeee', '#ececec']

    y = fig_h - 0.35 - box_h
    centers = []
    for i, (name, mods, what, artifacts) in enumerate(LAYERS):
        ax.add_patch(FancyBboxPatch((0.25, y), 6.6, box_h,
                                    boxstyle='round,pad=0.04,rounding_size=0.08',
                                    linewidth=1.1, edgecolor='#555',
                                    facecolor=colors[i % len(colors)]))
        ax.text(0.45, y + box_h - 0.24, name, fontsize=10.5, fontweight='bold',
                va='center')
        ax.text(0.45, y + box_h - 0.52, mods, fontsize=7.5, style='italic',
                color='#333', va='center')
        ax.text(2.75, y + box_h / 2 - 0.08, what, fontsize=7.6, va='center')

        # артефакти на диску — праворуч, поза блоком шару
        ax.text(7.15, y + box_h / 2, artifacts, fontsize=7, va='center',
                family='monospace', color='#224')
        centers.append(y)
        y -= box_h + gap

    for i in range(n - 1):
        y_from = centers[i]
        y_to = centers[i + 1] + box_h
        ax.add_patch(FancyArrowPatch((3.5, y_from), (3.5, y_to),
                                     arrowstyle='-|>', mutation_scale=14,
                                     linewidth=1.2, color='#444'))
        ax.text(3.65, (y_from + y_to) / 2, CONTRACTS[i], fontsize=7,
                va='center', color='#333')

    ax.text(7.15, fig_h - 0.18, 'матеріалізація на диску', fontsize=7.5,
            fontweight='bold', color='#224')
    fig.tight_layout()
    p = out_dir / 'architecture_layers.png'
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


#: Кроки діагностики українською, в порядку виконання: ідентифікатор кроку ->
#: (заголовок, пояснення).
#:
#: Чому список, а не читання з конвеєра. `reporting` лежить нижче за
#: `pipelines` і імпортувати його не може — це правило перевіряє
#: `test_dependencies_point_downwards`. Але й малювати схему з пам'яті не
#: можна: саме так крок вилучення тренувальних сполук з'явився в коді, а на
#: схемі його не було. Тому порядок і склад цього словника звіряє з живим
#: конвеєром тест `test_pipeline_diagram_matches_pipeline`, якому обидва шари
#: доступні. Доданий крок завалить його на наступному ж прогоні.
STEP_UK: dict[str, tuple[str, str]] = {
    'load_model': ('Завантаження моделей',
                   'метамодель рівня, класифікатор типу\nі модель рівня прикладу'),
    'load_dataset': ('Завантаження набору',
                     'таблиця контракту\nі чотири представлення'),
    'drop_training': ('Вилучення тренувальних',
                      'сполуки, що вже є в навчальних даних,\n'
                      'відкидаються; решта перевіряється'),
    'two_stage': ('Двоетапне оцінювання',
                  'груба оцінка ε̂⁽⁰⁾, еталон ẑ₀,\nуточнення до збіжності (п. 2.3.6)'),
    'clusters': ('Локалізація',
                 'кластери Бутіни,\nперестановочний тест'),
    'audit': ('Перелік для куратора',
              'ранжування сполук\nіз причинами підозри'),
    'save': ('Збереження', 'артефакти прогону\nта підсумок'),
}


def pipeline_figure(out_dir: Path) -> Path:
    """Сценарій діагностики набору користувача (п. 2.5), як послідовність кроків.

    Склад кроків узято з `STEP_UK`, а його відповідність конвеєрові тримає
    тест, тож схема не може тихо розійтися з реалізацією.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    steps = [(f'{i}. {title}', body)
             for i, (title, body) in enumerate(STEP_UK.values(), start=1)]
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = 4
    rows = (len(steps) + cols - 1) // cols
    fig, ax = plt.subplots(figsize=(3.0 * cols, 2.3 * rows))
    ax.set_xlim(0, cols * 2.4)
    ax.set_ylim(0, rows * 2.2)
    ax.axis('off')

    pos = []
    for i, (title, body) in enumerate(steps):
        r, c = divmod(i, cols)
        # непарні ряди читаються справа наліво, щоб стрілки не перетиналися
        cc = c if r % 2 == 0 else cols - 1 - c
        x = cc * 2.4 + 0.15
        y = (rows - 1 - r) * 2.2 + 0.35
        ax.add_patch(FancyBboxPatch((x, y), 2.1, 1.35,
                                    boxstyle='round,pad=0.04,rounding_size=0.08',
                                    linewidth=1.0, edgecolor='#555',
                                    facecolor='#eef3f8'))
        ax.text(x + 1.05, y + 1.08, title, fontsize=8.5, fontweight='bold',
                ha='center', va='center')
        ax.text(x + 1.05, y + 0.52, body, fontsize=7, ha='center', va='center')
        pos.append((x, y))

    for i in range(len(steps) - 1):
        x0, y0 = pos[i]
        x1, y1 = pos[i + 1]
        if abs(y0 - y1) < 0.1:                       # у межах ряду
            a = (x0 + 2.1, y0 + 0.68) if x1 > x0 else (x0, y0 + 0.68)
            b = (x1, y1 + 0.68) if x1 > x0 else (x1 + 2.1, y1 + 0.68)
        else:                                        # перехід між рядами
            a, b = (x0 + 1.05, y0), (x1 + 1.05, y1 + 1.35)
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
                                     linewidth=1.1, color='#444'))

    fig.tight_layout()
    p = out_dir / 'architecture_pipeline.png'
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def make_all(out_dir: Path) -> list[Path]:
    return [architecture_figure(out_dir), pipeline_figure(out_dir),
            sequence_figure(out_dir), two_level_figure(out_dir)]


#: Повідомлення діаграми послідовності (рис. 2.3), у порядку часу:
#: (від, до, підпис, вид). Вид: 'call' — суцільна стрілка, 'return' —
#: пунктирна, 'self' — виклик самого себе.
#:
#: Діаграму раніше було намальовано вручну, і вона розійшлася з реалізацією
#: так само тихо, як і схема сценарію: крок вилучення вже бачених сполук
#: з'явився в конвеєрі, а на діаграмі його не було. Тепер вона будується з
#: цього переліку, тож правка — це правка коду, а не перемальовування в
#: сторонньому редакторі.
#:
#: Автоматично звірити її з конвеєром, як `STEP_UK`, не можна: тут інша
#: зернистість — один крок конвеєра дає кілька повідомлень, а частина
#: повідомлень (відповіді користувачеві) кроків не має зовсім. Тому цей
#: перелік лишається під наглядом людини, і це сказано прямо, а не прикрито
#: тестом, який насправді нічого б не перевіряв.
ACTORS = ['Користувач', 'Data Layer', 'Ensemble Layer',
          'Feature Extraction\nLayer', 'Meta Layer', 'Кластерний\nаналіз',
          'Конформне\nкалібрування']

MESSAGES = [
    (0, 1, 'Завантажує набір (SMILES + мітки)', 'call'),
    (1, 0, 'Статистика підготовки (дублікати тощо)', 'return'),
    (1, 1, 'Вилучення сполук, уже бачених при навчанні', 'self'),
    (1, 0, 'Скільки вилучено і скільки лишилося', 'return'),
    (1, 2, 'Стандартизовані дані', 'call'),
    (2, 2, "CV-навчання п'яти моделей", 'self'),
    (2, 3, 'out-of-fold прогнози + траєкторії', 'return'),
    (3, 3, 'Обчислення вектора ознак z', 'self'),
    (3, 4, 'Вектор z', 'call'),
    (4, 4, 'Ітерація 1 — груба оцінка ε̂⁽⁰⁾, sᵢ', 'self'),
    (4, 2, 'Перенавчання на очищеному наборі', 'call'),
    (2, 4, 'Оновлений профіль ẑ₀', 'return'),
    (4, 4, 'Ітерація 2 — уточнена оцінка ε̂', 'self'),
    (4, 5, 'Запит аналізу кластерів [p̂(STRUCT) вище порога]', 'call'),
    (5, 4, 'Підозрілі кластери', 'return'),
    (4, 6, 'ε̂, ε̂hi', 'call'),
    (6, 4, 'Скориговані передбачувальні множини', 'return'),
    (4, 0, 'Діагностичний звіт', 'return'),
]


def sequence_figure(out_dir: Path) -> Path:
    """Діаграма послідовності діагностики набору (рис. 2.3)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(ACTORS)
    dx, dy = 2.6, 0.62
    top, bottom = 1.0, 1.0
    h = top + bottom + dy * (len(MESSAGES) + 0.4)
    fig, ax = plt.subplots(figsize=(0.95 * dx * n / 2.0, h * 0.62))
    ax.set_xlim(-1.3, dx * (n - 1) + 1.3)
    ax.set_ylim(0, h)
    ax.axis('off')

    def box(i, y):
        ax.add_patch(FancyBboxPatch((i * dx - 1.05, y - 0.26), 2.1, 0.52,
                                    boxstyle='round,pad=0.03,rounding_size=0.06',
                                    linewidth=1.0, edgecolor='#4a5b6b',
                                    facecolor='#eef3f8'))
        ax.text(i * dx, y, ACTORS[i], fontsize=7.5, ha='center', va='center')

    for i in range(n):
        box(i, h - top * 0.55)
        box(i, bottom * 0.55)
        ax.plot([i * dx, i * dx], [bottom * 0.55 + 0.26, h - top * 0.55 - 0.26],
                color='#4a5b6b', linewidth=0.9, zorder=0)

    y = h - top - 0.35
    for src, dst, label, kind in MESSAGES:
        style = '--' if kind == 'return' else '-'
        if kind == 'self':
            x = src * dx
            ax.add_patch(FancyArrowPatch((x, y), (x, y - 0.26),
                                         connectionstyle='arc3,rad=-1.8',
                                         arrowstyle='-|>', mutation_scale=9,
                                         linewidth=0.9, color='#2f3b47'))
            ax.text(x + 0.45, y + 0.06, label, fontsize=6.8, ha='left',
                    va='center')
        else:
            x0, x1 = src * dx, dst * dx
            ax.annotate('', xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle='-|>', linestyle=style,
                                        linewidth=0.9, color='#2f3b47',
                                        shrinkA=0, shrinkB=0))
            ax.text((x0 + x1) / 2, y + 0.1, label, fontsize=6.8, ha='center',
                    va='bottom')
        y -= dy

    fig.tight_layout()
    p = out_dir / 'architecture_sequence.png'
    fig.savefig(p, dpi=190)
    plt.close(fig)
    return p


# --------------------------------------------- рис. 2.1: дворівневе навчання

#: Кроки дворівневого навчання, у порядку виконання. Текст у рамці береться
#: зі списку механізмів `noise.types` конфігурації, а не вписується: на
#: намальованій вручну версії цієї схеми стояло «τ ∈ {SYM, ASYM, STRUCT}»,
#: тобто три механізми, тоді як вибірка породжується чотирма. Схема
#: суперечила і тексту, і коду, і ніщо не могло цього виявити.
TWO_LEVEL_STEPS = [
    ('Базовий набір\nданих D', None),
    ('Генератор синтетичного шуму\nмеханізм τ ∈ {{{types}}},\nрівень ε, '
     'рівно m = round(ε·n) змін', None),
    ('Зашумлена копія\nD̃(ε, τ) та маска змін m', None),
    ('Ансамбль п\'яти базових моделей:\nперехресна валідація на D̃(ε, τ)', None),
    ('Оператор Φ: вектор\nповедінкових ознак z', None),
    ('Нормування щодо еталона\nz̃ = (z − z₀) ⊘ (|z₀| + δ)', None),
    ('Мета-приклад\nz̃ → (ε, τ, маска)', None),
    ('Навчальна вибірка\nмета-рівня', None),
    ('Метамодель\nGε(z̃), Gτ(z̃), Gs(z̃)', None),
]


def two_level_figure(out_dir: Path, noise_types: list[str] | None = None) -> Path:
    """Рис. 2.1. Схема дворівневого навчання системи.

    Гілка еталонного профілю показана окремо, бо вона є джерелом головного
    обмеження методу: на реальному наборі z₀ не спостерігається (п. 2.1.5).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    if noise_types is None:
        try:
            from ..core import load_config
            noise_types = list(load_config(None).noise['types'])
        except Exception:
            noise_types = ['SYM', 'ASYM', 'STRUCT', 'IDN']

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [t.format(types=', '.join(noise_types)) if '{types}' in t else t
              for t, _ in TWO_LEVEL_STEPS]

    rows, per = [], 3
    for i in range(0, len(labels), per):
        rows.append(labels[i:i + per])
    fig_w, box_w, box_h = 11.0, 3.1, 1.15
    fig_h = len(rows) * (box_h + 0.95) + 1.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis('off')

    # Розкладка «змійкою»: парні рядки зліва направо, непарні — справа
    # наліво. Тоді перехід між рядками є коротким вертикальним відрізком
    # під крайнім блоком, і жодна стрілка не перетинає рамок. За прямого
    # розкладу стрілка переносу йшла б через увесь рядок навскіс.
    pos = {}
    k = 0
    for r, row in enumerate(rows):
        y = fig_h - 1.0 - r * (box_h + 0.95) - box_h
        gap = (fig_w - len(row) * box_w) / (len(row) + 1)
        порядок = range(len(row)) if r % 2 == 0 else reversed(range(len(row)))
        for c, text in zip(порядок, row):
            x = gap + c * (box_w + gap)
            ax.add_patch(FancyBboxPatch(
                (x, y), box_w, box_h,
                boxstyle='round,pad=0.04,rounding_size=0.08',
                fc='#eef4fb', ec='#2d4f73', lw=1.1))
            ax.text(x + box_w / 2, y + box_h / 2, text, ha='center',
                    va='center', fontsize=7.8)
            pos[k] = (x, y, x + box_w, y + box_h)
            k += 1

    def arrow(a, b):
        xa, ya, xa2, ya2 = pos[a]
        xb, yb, xb2, yb2 = pos[b]
        той_самий_рядок = abs((ya + ya2) - (yb + yb2)) < 0.1
        if той_самий_рядок:
            вправо = xb > xa
            s = (xa2, (ya + ya2) / 2) if вправо else (xa, (ya + ya2) / 2)
            e = (xb, (yb + yb2) / 2) if вправо else (xb2, (yb + yb2) / 2)
        else:
            s, e = ((xa + xa2) / 2, ya), ((xb + xb2) / 2, yb2)
        ax.add_patch(FancyArrowPatch(s, e, arrowstyle='-|>', mutation_scale=11,
                                     lw=1.0, color='#2d4f73'))

    for i in range(len(labels) - 1):
        arrow(i, i + 1)

    # Гілка еталонного профілю: ансамбль на чистому D дає z₀, який і є
    # дільником у нормуванні. На реальному наборі ця гілка недоступна.
    bx, by = 0.6, 0.35
    ax.add_patch(FancyBboxPatch((bx, by), 4.6, 0.8,
                                boxstyle='round,pad=0.04,rounding_size=0.08',
                                fc='#fdf3e3', ec='#a5731f', lw=1.1, ls='--'))
    ax.text(bx + 2.3, by + 0.4,
            'Ансамбль на чистому D → еталонний профіль z₀\n'
            '(на реальному наборі не спостерігається, п. 2.3.6)',
            ha='center', va='center', fontsize=7.6, color='#7a5313')
    i_norm = next(i for i, t in enumerate(labels) if t.startswith('Нормування'))
    xн, yн, xн2, yн2 = pos[i_norm]
    ax.add_patch(FancyArrowPatch((bx + 2.3, by + 0.8),
                                 ((xн + xн2) / 2, yн),
                                 arrowstyle='-|>', mutation_scale=11, lw=1.0,
                                 ls='--', color='#a5731f',
                                 connectionstyle='arc3,rad=-0.18'))

    fig.tight_layout()
    out = out_dir / 'two_level_training.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out
