"""Зведений діагностичний звіт за всіма етапами конвеєра + графіки."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Cfg, Paths, env_versions


def _primary_scheme(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Рядки лише за найсуворішою наявною схемою перевірки (ADR-0004).

    Таблиці з кількома схемами (наприклад `instance_auroc.csv`) не можна
    усереднювати по схемах: вони вимірюють різні протоколи.
    """
    if 'scheme' not in df.columns or not len(df):
        return df, None
    have = set(df['scheme'])
    s = next((x for x in ('lodo_oe', 'losfo', 'lodo') if x in have), None)
    return (df[df['scheme'] == s], s) if s else (df, None)


def _read_csv(p: Path) -> pd.DataFrame:
    """Таблиця зі звіту, або порожня, якщо файла немає чи він без вмісту.

    Етап конвеєра може записати порожній файл: наприклад, SHAP не визначений
    для обраної архітектури метамоделі. Для звіту це просто відсутній розділ,
    а не причина падіння.
    """
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def _md_table(df: pd.DataFrame, cols: list[str] | None = None, n: int = 20) -> str:
    if df.empty:
        return '_немає даних_\n'
    d = df[[c for c in (cols or df.columns) if c in df.columns]].head(n).round(4)
    return d.to_markdown(index=False) + '\n'


def make_figures(paths: Paths) -> list[Path]:
    """Графіки для розділу з результатами."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figs: list[Path] = []
    d = paths.reporting / 'figures'
    d.mkdir(parents=True, exist_ok=True)

    lp = paths.reporting / 'lodo_predictions.parquet'
    if lp.exists():
        t = pd.read_parquet(lp)
        reg = t[t['arch'] != 'type_clf'].dropna(subset=['eps_hat'])
        if len(reg):
            best = reg.groupby('arch')['eps_hat'].count().idxmax()
            r = reg[reg['arch'] == best]
            fig, ax = plt.subplots(figsize=(5.5, 5))
            for ntype, grp in r.groupby('noise_type'):
                ax.scatter(grp['eps_true'], grp['eps_hat'], s=14, alpha=0.7, label=ntype)
            lim = [0, max(0.5, float(r['eps_true'].max()) * 1.05)]
            ax.plot(lim, lim, 'k--', lw=1)
            ax.set_xlabel('істинний рівень шуму ε')
            ax.set_ylabel('оцінка ε̂')
            ax.set_title(f'Оцінювання рівня шуму (LODO, {best})')
            ax.legend(fontsize=8)
            fig.tight_layout()
            p = d / 'eps_scatter.png'
            fig.savefig(p, dpi=150)
            plt.close(fig)
            figs.append(p)

            fig, ax = plt.subplots(figsize=(6, 4))
            r2 = r.sort_values('eps_true')
            ax.plot(r2['eps_true'], r2['eps_hi'] - r2['eps_lo'], '.', ms=5)
            ax.set_xlabel('істинний рівень шуму ε')
            ax.set_ylabel('ширина 90% інтервалу')
            ax.set_title('Ширина довірчого інтервалу')
            fig.tight_layout()
            p = d / 'interval_width.png'
            fig.savefig(p, dpi=150)
            plt.close(fig)
            figs.append(p)

    figs += _figures_validation(paths, d)
    figs += _figures_robustness(paths, d)
    figs += _figures_data(paths, d)

    # Одинадцять рисунків розділу 4 малює `thesis_figures` з модуля, спільного
    # з вебзастосунком. Тут вони не дублюються: два незалежні шляхи від одного
    # артефакту до одного рисунка розходяться тихо.
    from .thesis_figures import make_all as _thesis_figures
    figs += [v for v in _thesis_figures(paths, d).values() if isinstance(v, Path)]

    # схеми архітектури для розділу 3 — малюються з тих самих констант, що й
    # конвеєр, тому не можуть тихо розійтися з реалізацією
    from .diagrams import make_all as _architecture_figures
    figs += _architecture_figures(d)
    return [f for f in figs if f is not None]


# --------------------------------------------------------- рисунки розділу 4


def _save(fig, p: Path):
    """Зберігає рисунок, якщо його не малює `thesis_figures`.

    Частина блоків нижче будувала ті самі рисунки розділу 4 з інших зведених
    таблиць (`robustness_value.csv` замість `robustness_summary.csv` і таке
    інше). Вони лишаються як робочі зрізи для внутрішнього звіту, але писати
    під тими самими іменами більше не можуть: інакше результат залежав би від
    того, який блок виконався останнім, а це саме та розбіжність, проти якої
    зведено `figure_data`. Такий рисунок просто не записується.
    """
    import matplotlib.pyplot as plt

    from .thesis_figures import NAMES as _THESIS

    if p.stem in set(_THESIS.values()):
        plt.close(fig)
        return None
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _figures_validation(paths: Paths, d: Path) -> list[Path]:
    """Схеми перевірки, умовне покриття, інтерпретація ознак."""
    import matplotlib.pyplot as plt

    out: list[Path] = []

    # 1. Вплив схеми перевірки — головний результат роботи (ADR-0004)
    m = _read_csv(paths.reporting / 'lodo_metrics.csv')
    if len(m) and 'scheme' in m.columns:
        order = [s for s in ('lodo', 'lodo_oe', 'losfo') if s in set(m['scheme'])]
        titles = {'lodo': 'lodo\n(протікає)', 'lodo_oe': 'lodo_oe\n(основна)',
                  'losfo': 'losfo\n(найсуворіша)'}
        # Лише **обрана** архітектура, а не середнє по всіх: інакше числа на
        # рисунку не збігалися б із таблицею цільових значень у тексті та з тим,
        # що показує веб-інтерфейс.
        arch = None
        mj = paths.models / 'meta_model.json'
        if mj.exists():
            try:
                arch = json.loads(mj.read_text(encoding='utf-8')).get('arch')
            except Exception:
                arch = None
        reg = m[m['arch'] != 'type_clf']
        if arch and arch in set(reg['arch']):
            reg = reg[reg['arch'] == arch]
        clf = m[m['arch'] == 'type_clf']
        panels = [('mae', reg, 'MAE(ε̂)', 0.05, 'менше — краще'),
                  ('r2', reg, 'R²(ε̂)', 0.85, 'більше — краще'),
                  ('type_bacc', clf, 'Збал. точність типу', 0.75, 'більше — краще')]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        for ax, (col, src, label, target, hint) in zip(axes, panels):
            if col not in src.columns:
                continue
            vals = [float(src.loc[src['scheme'] == s, col].mean()) for s in order]
            ax.bar([titles.get(s, s) for s in order], vals, color='#4878a8')
            ax.axhline(target, color='crimson', ls='--', lw=1.2,
                       label=f'ціль {target} ({hint})')
            for i, v in enumerate(vals):
                ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
            ax.set_title(label, fontsize=10)
            ax.legend(fontsize=7)
        fig.suptitle('Схема перевірки визначає результат'
                     + (f' (архітектура {arch})' if arch else ''), fontsize=11)
        out.append(_save(fig, d / 'validation_schemes.png'))

    # 2. Умовне покриття за рівнем шуму: маргінальне покриття може бути
    #    номінальним і при систематичному промаху на окремих рівнях
    cc = _read_csv(paths.reporting / 'conditional_coverage.csv')
    if len(cc) and {'grp', 'picp'} <= set(cc.columns):
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(range(len(cc)), cc['picp'], color='#6a9f58')
        ax.axhline(0.90, color='k', ls='--', lw=1, label='номінал 0,90')
        ax.set_xticks(range(len(cc)))
        ax.set_xticklabels([str(g) for g in cc['grp']], rotation=20, fontsize=7)
        ax.set_xlabel('інтервал істинного рівня шуму ε')
        ax.set_ylabel('емпіричне покриття')
        ax.set_title('Умовне покриття довірчого інтервалу за рівнем шуму')
        ax.legend(fontsize=8)
        out.append(_save(fig, d / 'conditional_coverage.png'))

    # 3. Інтерпретація: які саме аномалії поведінки ансамблю дають висновок
    for src, title, fname in (
            ('shap_eps_importance.csv', 'оцінювання рівня шуму', 'shap_eps.png'),
            ('shap_type_importance.csv', 'класифікації типу шуму', 'shap_type.png')):
        s = _read_csv(paths.reporting / src)
        if not len(s) or 'feature' not in s.columns:
            continue
        s = s.sort_values('mean_abs_shap', ascending=False).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.barh(s['feature'], s['mean_abs_shap'], color='#8a6fae')
        ax.set_xlabel('середній |SHAP|')
        ax.set_title(f'Топ-15 ознак для {title}', fontsize=10)
        ax.tick_params(axis='y', labelsize=7)
        out.append(_save(fig, d / fname))

    return out


def _figures_robustness(paths: Paths, d: Path) -> list[Path]:
    """Цінність оцінки ε̂ та поверхня хибної специфікації."""
    import matplotlib.pyplot as plt
    import numpy as np

    out: list[Path] = []

    # 4. Приріст AUROC за методами й джерелами ε
    rv = _read_csv(paths.reporting / 'robustness_value.csv')
    if len(rv) and {'method', 'eps_source', 'delta_auroc_mean'} <= set(rv.columns):
        piv = rv.pivot_table(index='method', columns='eps_source',
                             values='delta_auroc_mean')
        fig, ax = plt.subplots(figsize=(8, 4))
        piv.plot.bar(ax=ax, width=0.8)
        ax.axhline(0, color='k', lw=1)
        ax.set_ylabel('приріст AUROC щодо навчання без корекції')
        ax.set_title('Цінність оцінки ε̂ для шумостійкого навчання', fontsize=10)
        ax.legend(fontsize=7, ncol=2, title='джерело ε', title_fontsize=7)
        ax.tick_params(axis='x', rotation=0)
        out.append(_save(fig, d / 'robustness_gain.png'))

    # 5. Поверхня хибної специфікації: теплова карта (справжній ε x заданий ε).
    #    Рядок ε_справжній = 0 показує ціну корекції набору, який її не потребує.
    sr = _read_csv(paths.reporting / 'surface_raw.csv')
    if len(sr) and {'method', 'eps_assumed', 'eps_true', 'auroc'} <= set(sr.columns):
        fixed = sr[~sr['eps_free'].astype(bool)] if 'eps_free' in sr.columns else sr
        fixed = fixed.copy()
        # Справжній рівень записаний як фактичний (eps_actual), тому значення
        # 0,0497 і 0,0500 потрапляли в різні рядки теплової карти, і частина
        # рядків мала одну-єдину копію. Групуємо за номінальним рівнем сітки:
        # це той рівень, за яким сценарій і задумано, а відхилення від нього
        # не перевищує 0,0009 (п. 4.2.3).
        рівні = sorted(fixed['eps_assumed'].unique())
        if рівні:
            сітка = np.asarray(sorted(set(
                list(рівні) + [0.02, 0.08, 0.11, 0.14, 0.17, 0.36, 0.42, 0.48])))
            idx = np.abs(fixed['eps_true'].to_numpy()[:, None] - сітка[None, :]) \
                .argmin(axis=1)
            fixed['eps_true'] = сітка[idx]
        methods = sorted(fixed['method'].unique())
        if methods:
            fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8),
                                     squeeze=False)
            for ax, meth in zip(axes[0], methods):
                piv = (fixed[fixed['method'] == meth]
                       .pivot_table(index='eps_true', columns='eps_assumed',
                                    values='auroc', aggfunc='mean'))
                if piv.empty:
                    continue
                im = ax.imshow(piv.to_numpy(), aspect='auto', origin='lower',
                               cmap='viridis')
                ax.set_xticks(range(len(piv.columns)))
                ax.set_xticklabels([f'{c:.2f}' for c in piv.columns], rotation=90,
                                   fontsize=6)
                ax.set_yticks(range(len(piv.index)))
                ax.set_yticklabels([f'{i:.2f}' for i in piv.index], fontsize=6)
                ax.set_xlabel('заданий ε', fontsize=8)
                ax.set_ylabel('справжній ε', fontsize=8)
                n_cells = (fixed[fixed['method'] == meth]
                           .groupby(['eps_true', 'eps_assumed']).size())
                ax.set_title(f'{meth} ({int(n_cells.min())}–{int(n_cells.max())} '
                             f'копій на комірку)', fontsize=8)
                fig.colorbar(im, ax=ax, fraction=0.046)
            fig.suptitle('Поверхня хибної специфікації рівня шуму (AUROC); '
                         f'методів: {len(methods)}', fontsize=10)
            out.append(_save(fig, d / 'surface_heatmap.png'))

    # 5а. Крива навчання за кількістю базових наборів
    gcv = _read_csv(paths.reporting / 'group_curve_summary.csv')
    if len(gcv) and {'k_groups', 'r2', 'type_bacc'} <= set(gcv.columns):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
        for ax, col, tgt, name in (
                (a1, 'r2', 0.85, 'R² оцінки рівня шуму'),
                (a2, 'type_bacc', 0.75, 'збал. точність типу')):
            ax.plot(gcv['k_groups'], gcv[col], 'o-')
            ax.axhline(tgt, ls='--', lw=1, color='k')
            ax.text(gcv['k_groups'].max(), tgt + 0.012, f'ціль {tgt}'.replace('.', ','),
                    fontsize=7, ha='right')
            ax.set_xlabel('навчальних наборів', fontsize=8)
            ax.set_title(name, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.set_ylim(0, 1.0)
            last = gcv[col].diff().iloc[-1]
            ax.annotate(f'останній набір: {last:+.3f}'.replace('.', ','),
                        xy=(gcv['k_groups'].iloc[-1], gcv[col].iloc[-1]),
                        xytext=(-6, -24), textcoords='offset points',
                        fontsize=7, ha='right',
                        arrowprops=dict(arrowstyle='->', lw=0.8))
        fig.suptitle('Крива вийшла на полицю: цілі недосяжні доданням наборів '
                     'того самого типу', fontsize=9)
        out.append(_save(fig, d / 'group_curve.png'))

    # 5б. Розклад за режимом перенесення (ADR-0006)
    rg = _read_csv(paths.reporting / 'domain_regime.csv')
    if len(rg) and {'arch', 'режим', 'mae'} <= set(rg.columns):
        sub = rg[rg['mae'].notna()]
        if len(sub):
            piv = sub.pivot_table(index='arch', columns='режим', values='mae')
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            x = np.arange(len(piv))
            for k, col in enumerate(piv.columns):
                b = ax.bar(x + (k - (len(piv.columns) - 1) / 2) * 0.35, piv[col],
                           0.35, label=str(col))
                ax.bar_label(b, fmt='%.3f', fontsize=7, padding=2)
            ax.axhline(0.05, ls='--', lw=1, color='k')
            ax.text(len(piv) - 0.4, 0.052, 'ціль 0,05', fontsize=7, ha='right')
            ax.set_xticks(x)
            ax.set_xticklabels(piv.index, fontsize=8)
            ax.set_ylabel('MAE оцінки рівня шуму', fontsize=8)
            ax.set_title('Похибка за режимом перенесення: зведений показник '
                         'усереднював два різні режими', fontsize=9)
            ax.legend(fontsize=8)
            out.append(_save(fig, d / 'domain_regime.png'))

    # 6. Порівняння режимів трансформера (п. 2.2.1)
    ca = _read_csv(paths.reporting / 'chemberta_compare.csv')
    cs = _read_csv(paths.reporting / 'chemberta_summary.csv')
    if len(ca) and {'metric', 'finetune', 'frozen'} <= set(ca.columns):
        # Якість і вартість — на різних панелях і в різних шкалах. Спільна
        # шкала від нуля ховала б різницю в якості (вона мала) і водночас
        # робила б невидимою різницю у вартості (вона в сотні разів).
        names = {'auroc_obs': 'AUROC\nкласифікації',
                 'auroc_noise_detection': 'AUROC виявлення\nзашумлених міток',
                 'train_val_gap': 'розрив\nнавчання/перевірка'}
        q = ca[ca['metric'] != 'train_val_gap'].reset_index(drop=True)
        has_cost = len(cs) and 'seconds_per_copy' in cs.columns
        fig, axes = plt.subplots(1, 2 if has_cost else 1,
                                 figsize=(8.0 if has_cost else 5.0, 3.6),
                                 gridspec_kw={'width_ratios': [2, 1]} if has_cost else None)
        ax = axes[0] if has_cost else axes
        x = np.arange(len(q))
        b1 = ax.bar(x - 0.2, q['frozen'], 0.4, label='заморожений кодувальник')
        b2 = ax.bar(x + 0.2, q['finetune'], 0.4, label='донавчання')
        for bars in (b1, b2):
            ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels([names.get(m, m) for m in q['metric']], fontsize=8)
        lo = float(min(q['frozen'].min(), q['finetune'].min()))
        hi = float(max(q['frozen'].max(), q['finetune'].max()))
        ax.set_ylim(max(0.5, lo - 0.06), hi + 0.04)   # шкала обрізана — див. підпис
        ax.set_ylabel('AUROC (шкала обрізана)', fontsize=8)
        ax.set_title('Якість', fontsize=9)
        ax.legend(fontsize=8, loc='lower left')

        if has_cost:
            ax2 = axes[1]
            by = cs.set_index('mode')['seconds_per_copy']
            vals = [float(by.get('frozen', np.nan)), float(by.get('finetune', np.nan))]
            bars = ax2.bar(['заморожений', 'донавчання'], vals,
                           color=['tab:blue', 'tab:orange'])
            ax2.bar_label(bars, fmt='%.1f с', fontsize=7, padding=2)
            ax2.set_yscale('log')
            ax2.set_ylabel('секунд на копію (лог. шкала)', fontsize=8)
            ax2.set_title('Вартість', fontsize=9)
            ax2.tick_params(labelsize=8)
            if all(np.isfinite(vals)) and vals[0] > 0:
                ax2.text(0.5, 0.92, f'×{vals[1] / vals[0]:.0f}', ha='center',
                         transform=ax2.transAxes, fontsize=10, fontweight='bold')

        fig.suptitle('Режими SMILES-трансформера: донавчання проти замороженого '
                     'кодувальника', fontsize=10)
        out.append(_save(fig, d / 'chemberta_modes.png'))

    return out


def _figures_data(paths: Paths, d: Path) -> list[Path]:
    """Дані: перетин наборів, склад фолд, діагностика реальних наборів."""
    import json

    import matplotlib.pyplot as plt
    import numpy as np

    out: list[Path] = []

    # 7. Перетин базових наборів — обґрунтування схем перевірки (ADR-0004)
    p = paths.reporting / 'overlap_matrix.csv'
    if p.exists():
        M = pd.read_csv(p, index_col=0)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(M.to_numpy(), cmap='magma', vmin=0, vmax=1)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index, fontsize=6)
        for i in range(len(M.index)):
            for j in range(len(M.columns)):
                v = float(M.iloc[i, j])
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5,
                        color='white' if v < 0.6 else 'black')
        ax.set_title('Перетин базових наборів за структурою\n(частка меншого набору)',
                     fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
        out.append(_save(fig, d / 'overlap_matrix.png'))

    # 8. Склад каркасних фолд: чи потрібна стратифікація за міткою
    fc = _read_csv(paths.reporting / 'folds_composition.csv')
    if len(fc) and {'dataset', 'scheme', 'pos_rate_spread'} <= set(fc.columns):
        piv = fc.pivot_table(index='dataset', columns='scheme',
                             values='pos_rate_spread')
        fig, ax = plt.subplots(figsize=(8, 4))
        piv.plot.bar(ax=ax, width=0.8)
        ax.set_ylabel('розкид частки позитивних за фолдами')
        ax.set_title('Стратифікація каркасних фолд за міткою', fontsize=10)
        ax.tick_params(axis='x', labelsize=6, rotation=80)
        ax.legend(fontsize=8)
        out.append(_save(fig, d / 'folds_composition.png'))

    # 9. Діагностика реальних наборів: ε̂ з довірчим інтервалом
    rows = []
    for sub in sorted(paths.reporting.glob('diagnosis_*')):
        f = sub / 'summary.json'
        if not f.exists():
            continue
        try:
            s = json.loads(f.read_text(encoding='utf-8'))
        except Exception:
            continue
        if 'eps_hat' not in s:
            continue
        rows.append({'dataset': s.get('dataset', sub.name), 'eps_hat': s['eps_hat'],
                     'eps_lo': s.get('eps_lo', np.nan), 'eps_hi': s.get('eps_hi', np.nan),
                     'type_pred': s.get('type_pred', '')})
    if rows:
        t = pd.DataFrame(rows).sort_values('eps_hat')
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        yy = np.arange(len(t))
        ax.errorbar(t['eps_hat'], yy,
                    xerr=[t['eps_hat'] - t['eps_lo'], t['eps_hi'] - t['eps_hat']],
                    fmt='o', ms=5, capsize=3, lw=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{r.dataset}  [{r.type_pred}]" for r in t.itertuples()],
                           fontsize=7)
        ax.set_xlabel('оцінка рівня шуму ε̂ з 90 % інтервалом')
        ax.set_title('Діагностика реальних наборів даних', fontsize=10)
        ax.grid(axis='x', alpha=0.3)
        out.append(_save(fig, d / 'real_datasets_eps.png'))

    return out


def build_report(cfg: Cfg, paths: Paths) -> Path:
    L: list[str] = []
    A = L.append
    A('# Діагностика шуму розмітки в наборах даних гепатотоксичності\n')
    A('Автоматично згенерований звіт конвеєра (розділ 2 пояснювальної записки).\n')

    ds = _read_csv(paths.reporting / 'datasets.csv')
    A('## 1. Вхідні дані (п. 2.1.4)\n')
    A(_md_table(ds))

    dup = _read_csv(paths.reporting / 'duplicate_conflicts.csv')
    if len(dup):
        A('\n### Стандартизація та дедуплікація\n')
        A(_md_table(dup, ['dataset', 'raw', 'no_structure', 'duplicates_rows',
                          'conflicting_smiles', 'final', 'conflict_rate']))

    mp = paths.model_input / 'meta_all.parquet'
    if mp.exists():
        m = pd.read_parquet(mp)
        A('\n## 2. Мета-вибірка (п. 2.3.1)\n')
        A(f'- мета-прикладів: **{len(m)}** (з них еталонних CLEAN: '
          f'{int((m["noise_type"] == "CLEAN").sum())})\n')
        A(f'- базових наборів: {m["dataset"].nunique()}; '
          f'рівнів шуму: {m["eps_nominal"].nunique()}\n')
        A('\n' + _md_table(m.groupby(['dataset', 'noise_type']).size()
                           .rename('n').reset_index(), n=40))

    nv = paths.reporting / 'noise_verification.json'
    if nv.exists():
        j = json.loads(nv.read_text(encoding='utf-8'))
        A('\n### Верифікація генератора шуму\n')
        A(f'- максимальне відхилення фактичного рівня від заданого: '
          f'`{j["fidelity"]["max_abs_dev_from_nominal"]:.5f}`\n')
        A(f'- максимальний розкид фактичного рівня між типами: '
          f'`{j["fidelity"]["max_spread_across_types"]:.5f}`\n')
        A(f'- розрізненність типів за тривіальними статистиками: '
          f'`{json.dumps(j["trivial_separability"], ensure_ascii=False)}`\n')

    # --- схеми перевірки: величина зміщення від протікання (ADR-0004)
    ov = paths.reporting / 'overlap_matrix.csv'
    if ov.exists():
        M = pd.read_csv(ov, index_col=0)
        off = M.where(~pd.DataFrame(
            [[i == j for j in M.columns] for i in M.index],
            index=M.index, columns=M.columns))
        A('\n### Перетин базових наборів за структурою\n')
        A(f'- максимальний перетин між різними наборами: '
          f'**{off.max().max() * 100:.1f} %**\n')
        A(f'- медіанний перетин: {off.stack().median() * 100:.1f} %\n')
        A('\nСхема перевірки має сенс лише тоді, коли відкладений набір справді '
          'не присутній у навчанні. Тому поряд звітуються три схеми (ADR-0004).\n')
        A('\n' + _md_table((M * 100).round(1).reset_index(), n=20))

    allsch = _read_csv(paths.reporting / 'lodo_summary_all_schemes.csv')
    sc = _read_csv(paths.reporting / 'lodo_metrics.csv')
    if len(sc) and 'scheme' in sc.columns:
        agg = (sc[sc['arch'] != 'type_clf']
               .groupby(['scheme', 'arch'])[['mae', 'r2', 'picp']].mean()
               .round(4).reset_index())
        A('\n### Вплив схеми перевірки на метрики\n')
        A('`lodo` протікає (набори перетинаються), `lodo_oe` виключає з навчання '
          'набори з великим перетином, `losfo` відкладає цілу родину джерел. '
          'Різниця між ними і є величиною зміщення.\n')
        A('\n' + _md_table(agg, n=40))
        tc = (sc[sc['arch'] == 'type_clf']
              .groupby('scheme')[['type_bacc', 'type_macro_f1']].mean().round(4)
              .reset_index())
        if len(tc):
            A('\n' + _md_table(tc, n=10))

    cc = _read_csv(paths.reporting / 'conditional_coverage.csv')
    if len(cc):
        A('\n### Умовне покриття інтервалу за рівнем шуму\n')
        A('Маргінальне покриття може бути номінальним, приховуючи систематичний '
          'недобір на окремих рівнях шуму.\n')
        A('\n' + _md_table(cc, n=20))

    ci = _read_csv(paths.reporting / 'metric_ci.csv')
    if len(ci):
        A('\n### Довірчі інтервали метрик (ресемплінг наборів)\n')
        A('\n' + _md_table(ci, n=20))

    summ = _read_csv(paths.reporting / 'lodo_summary.csv')
    if len(summ):
        A('\n## 3. Метамодель-оркестратор (п. 2.2.2, п. 2.3.3)\n')
        A('### Порівняння архітектур (основна схема перевірки)\n')
        A(_md_table(summ, ['arch', 'mae', 'rmse', 'r2', 'picp', 'mpiw', 'type_bacc',
                           'type_macro_f1', 'n_features']))

    cmp_ = _read_csv(paths.reporting / 'arch_comparison.csv')
    if len(cmp_):
        A('\n### Попарне порівняння архітектур\n')
        A('Критерій знакових рангів Вілкоксона за розбиттями (незалежна одиниця '
          'спостереження — відкладений набір, а не мета-приклад), p-значення '
          'скориговані методом Голма: шість порівнянь без поправки дали б '
          'завищену кількість «значущих» відмінностей.\n')
        A('\n' + _md_table(cmp_, n=20))

    mt = paths.reporting / 'meta_targets.json'
    if mt.exists():
        j = json.loads(mt.read_text(encoding='utf-8'))
        A(f'\n### Відповідність цільовим значенням (п. 2.1.7), архітектура `{j["arch"]}`\n')
        rows = [{'метрика': k, 'значення': v['value'], 'ціль': f'{v["op"]} {v["target"]}',
                 'досягнуто': 'так' if v['met'] else 'ні'} for k, v in j['targets'].items()]
        A(_md_table(pd.DataFrame(rows)))

    lm = _read_csv(paths.reporting / 'lodo_metrics.csv')
    if len(lm):
        A('\n### Метрики за окремими розбиттями\n')
        A(_md_table(lm, ['held_out', 'arch', 'mae', 'r2', 'picp', 'mpiw', 'type_bacc',
                         'type_macro_f1'], n=60))

    sh = _read_csv(paths.reporting / 'shap_eps_importance.csv')
    if len(sh):
        A('\n### Інтерпретація: топ-15 ознак для оцінки рівня шуму (SHAP)\n')
        A(_md_table(sh, n=15))
    sht = _read_csv(paths.reporting / 'shap_type_importance.csv')
    if len(sht):
        A('\n### Інтерпретація: топ-15 ознак для класифікації типу шуму (SHAP)\n')
        A(_md_table(sht, n=15))

    ia, _ia_scheme = _primary_scheme(_read_csv(paths.reporting / 'instance_auroc.csv'))
    if len(ia):
        A('\n## 4. Діагностика окремої мітки (п. 2.3.4)\n')
        if _ia_scheme:
            A(f'\nСхема перевірки: `{_ia_scheme}`.\n')
        A(_md_table(ia.groupby('noise_type')[['instance_auroc', 'instance_auprc']]
                    .mean().reset_index()))
        near = ia[(ia['eps'] >= 0.15) & (ia['eps'] <= 0.25)]
        if len(near):
            A(f'\nAUROC(s) при ε ≈ 0,20 (ціль ≥ 0,80): '
              f'**{near["instance_auroc"].mean():.4f}**\n')
        co = _read_csv(paths.reporting / 'instance_coefficients.csv')
        if len(co):
            A('\n### Ваги логістичної моделі за типами шуму (локальна узгодженість)\n')
            A(_md_table(co[co['feature'] == 'local_agreement']))

    spikes = sorted(paths.reporting.glob('spike_*.csv'))
    if spikes:
        A('\n## 4a. Наскрізна валідація з відомою ґрунт-правдою\n')
        A('У реальний набір внесено шум відомого рівня й типу, після чого запущено '
          'звичайну процедуру діагностики. Це перевіряє повний шлях застосування '
          'системи, включно з двоетапним оцінюванням базового профілю (п. 2.3.6), '
          'якого не охоплює схема leave-one-dataset-out.\n')
        for p in spikes:
            t = _read_csv(p)
            sp = t[t['noise_type'] != 'NONE'] if 'noise_type' in t else t
            if not len(sp):
                continue
            A(f'\n### {p.stem.replace("spike_", "")}\n')
            A(_md_table(sp, ['noise_type', 'eps_spike', 'eps_expected', 'eps_hat', 'error',
                             'expected_in_ci', 'type_pred', 'instance_auroc'], n=20))
            A(f'\n- MAE відносно очікуваного рівня: **{sp["error"].abs().mean():.4f}**\n'
              f'- систематичне зміщення: {sp["error"].mean():+.4f}\n'
              f'- очікуване значення в 90% ДІ: {sp["expected_in_ci"].mean():.1%} випадків\n'
              f'- тип внесеного шуму визначено правильно: '
              f'{(sp["type_pred"] == sp["noise_type"]).mean():.1%} випадків\n'
              f'- середній AUROC(s) щодо саме внесених перевертань: '
              f'{sp["instance_auroc"].mean():.4f}\n')

    cs = _read_csv(paths.reporting / 'conformal_summary.csv')
    cp = paths.reporting / 'conformal_comparison.parquet'
    if cp.exists():
        C = pd.read_parquet(cp)
        A('\n## 5. Шумостійке конформне калібрування (п. 2.3.7)\n')
        A(_md_table(C.groupby('name')[['coverage_true', 'coverage_obs', 'coverage_gap',
                                       'avg_set_size', 'empty_rate']].mean().reset_index()))
        A('\n### Відхилення покриття від номіналу за типами шуму\n')
        A(_md_table(C.pivot_table(index='noise_type', columns='name', values='coverage_gap',
                                  aggfunc='mean').reset_index()))

    rb = paths.reporting / 'robustness.parquet'
    rbs = sorted(paths.reporting.glob('robustness_*.parquet'))
    if rb.exists() or rbs:
        t = pd.read_parquet(rb) if rb.exists() else pd.concat(
            [pd.read_parquet(f) for f in rbs], ignore_index=True)
        from ..analysis.robustness import EPS_METHODS, value_of_knowledge

        A('\n## 5a. Цінність оцінки ε̂ для шумостійкого навчання\n')
        A('Методи навчання, стійкі до шуму розмітки, приймають рівень шуму як вхідний '
          'параметр. Перевіряється, чи залежить їхня точність від того, наскільки '
          'правильно цей параметр задано. Моделі навчаються на **зашумлених** мітках, '
          'а оцінюються на **істинних** мітках відкладених каркасних фолд.\n')
        order = [c for c in ('none', 'default10', 'default20', 'estimated', 'oracle')
                 if c in set(t['eps_source'])]
        piv = t.pivot_table(index='method', columns='eps_source', values='auroc',
                            aggfunc='mean')[order].round(4)
        A('\n### AUROC щодо істинних міток\n')
        A(piv.reset_index().to_markdown(index=False) + '\n')

        sub = t[t['method'].isin(EPS_METHODS)]
        m = {s: float(sub[sub['eps_source'] == s]['auroc'].mean()) for s in order}
        if {'none', 'oracle', 'estimated', 'default20'} <= set(m):
            gain = m['oracle'] - m['none']
            A(f'\n- виграш від **точного** знання рівня шуму: '
              f'**{gain:+.4f}** AUROC;\n'
              f'- виграш від **оцінки системи** ε̂: {m["estimated"] - m["none"]:+.4f}'
              + (f' (відтворено {100 * (m["estimated"] - m["none"]) / gain:.0f} % '
                 f'виграшу оракула)' if abs(gain) > 1e-9 else '') + ';\n'
              f'- ціна використання стандартного значення 0,20 замість вимірювання: '
              f'{m["oracle"] - m["default20"]:+.4f};\n'
              f'- втрата через похибку оцінювання: {m["oracle"] - m["estimated"]:+.4f}.\n')

        A('\n### Приріст AUROC відносно навчання без корекції\n')
        A(_md_table(value_of_knowledge(t), ['method', 'eps_source', 'delta_auroc_mean',
                                            'delta_auroc_median', 'share_improved', 'n'],
                    n=40))
        A('\n### За типом шуму\n')
        A(sub.pivot_table(index='noise_type', columns='eps_source', values='auroc',
                          aggfunc='mean')[order].round(4).reset_index()
          .to_markdown(index=False) + '\n')

    xs = _read_csv(paths.reporting / 'cross_source_agreement.csv')
    if len(xs):
        A('\n## 6. Зовнішня валідність (п. 2.1.6)\n')
        A('### Міжджерельна узгодженість анотацій\n')
        A(_md_table(xs, ['source_a', 'source_b', 'n_overlap', 'disagreement_rate',
                         'cohen_kappa', 'independent']))
        if 'independent' in xs.columns and xs['independent'].any():
            ind = xs[xs['independent']]
            A(f'\nДля пар джерел, незалежних за побудовою, частка розбіжностей '
              f'становить {ind["disagreement_rate"].min():.3f}–'
              f'{ind["disagreement_rate"].max():.3f} (у середньому '
              f'{ind["disagreement_rate"].mean():.3f}). Це емпіричний орієнтир для '
              f'абсолютної величини ε̂ на реальних даних. Пари DILIrank/DILIst та '
              f'DILIrank/DILIrank 2.0 залежні за побудовою (DILIst включає мітки '
              f'DILIrank, а версія 2.0 є переглядом версії 1), тому їхня висока '
              f'узгодженість не є свідченням відсутності шуму.\n')
    ext = paths.reporting / 'external_validity.json'
    if ext.exists():
        j = json.loads(ext.read_text(encoding='utf-8'))
        if 'reclassification_control' in j:
            c = j['reclassification_control']
            A(f'\n### Контроль: перекласифіковані DILIrank v1 → 2.0\n'
              f'- сполук зі зміненою міткою: {c.get("n_flagged")}\n'
              f'- s̄ перекласифікованих: {c.get("s_mean_flagged"):.4f}, решти: '
              f'{c.get("s_mean_other"):.4f}\n'
              f'- AUROC розрізнення: **{c.get("auroc_flagged_vs_other"):.4f}**\n')
        if 'ambiguous_control' in j:
            c = j['ambiguous_control']
            A(f'\n### Контроль: сполуки Ambiguous-DILI-concern\n'
              f'- сполук: {c.get("n_flagged")}\n'
              f'- s̄ Ambiguous: {c.get("s_mean_flagged"):.4f}, решти: '
              f'{c.get("s_mean_other"):.4f}\n'
              f'- AUROC розрізнення: **{c.get("auroc_flagged_vs_other"):.4f}**\n')

    if ext.exists():
        j = json.loads(ext.read_text(encoding='utf-8'))
        cv = j.get('convergent_validity')
        if cv:
            A('\n### Конвергентна валідність оцінок ε̂\n')
            A(f'Якщо два незалежні джерела анотацій мають рівень помилок ε кожне й '
              f'помилки незалежні, частка розбіжностей між ними становить '
              f'2ε(1 − ε). Спостережувана міжджерельна розбіжність '
              f'{cv["disagreement_min"]:.3f}–{cv["disagreement_max"]:.3f} відповідає '
              f'рівню шуму окремого джерела **{cv["implied_eps_min"]:.3f}–'
              f'{cv["implied_eps_max"]:.3f}**. Це незалежний орієнтир, який не '
              f'використовує жодної інформації з мета-рівня.\n')
            rows = [{'набір': k, 'ε̂': round(v['eps_hat'], 4),
                     'ε̂lo': round(v['eps_lo'], 4), 'ε̂hi': round(v['eps_hi'], 4)}
                    for k, v in cv.get('estimates', {}).items()
                    if v.get('eps_hat') is not None]
            A(_md_table(pd.DataFrame(rows)))

    srf = _read_csv(paths.reporting / 'surface_optimal.csv')
    if len(srf):
        A('\n## Поверхня хибної специфікації рівня шуму (ADR-0005)\n')
        A('Якість шумостійкого методу як функція двох величин: справжнього рівня '
          'шуму і того рівня, який задали методові. Рядок із справжнім рівнем 0 '
          'показує ціну надмірної корекції на чистому наборі.\n')
        A('\n' + _md_table(srf, n=40))
        cost = _read_csv(paths.reporting / 'surface_cost.csv')
        if len(cost):
            A('\n### Втрата якості залежно від похибки задання ε\n')
            A('\n' + _md_table(cost, n=40))

    pb = paths.interim / 'panel_build_summary.json'
    if pb.exists():
        j = json.loads(pb.read_text(encoding='utf-8'))
        A('\n## Власні набори з панелі PubChem BioAssay\n')
        A('Незалежна від системи оцінка рівня шуму ε₀ за міжаналізною '
          'розбіжністю.\n')
        rows = [{'набір': k, 'аналізів': v.get('n_assays'),
                 'сполук з міткою': v.get('n_labeled'),
                 'позитивних': v.get('pos'), 'негативних': v.get('neg'),
                 'розбіжність': round(v.get('mean_pairwise_disagreement', 0), 4),
                 'ε₀': round(v.get('implied_epsilon', 0), 4)}
                for k, v in j.items()]
        A('\n' + _md_table(pd.DataFrame(rows), n=20))

    diags = sorted(paths.reporting.glob('diagnosis_*/summary.json'))
    if diags:
        A('\n## 7. Діагностика реальних наборів даних\n')
        rows = []
        for p in diags:
            j = json.loads(p.read_text(encoding='utf-8'))
            tp = j.get('type_proba', {})
            rows.append({'набір': j.get('dataset', p.parent.name), 'n': j.get('n'),
                         'ε̂': round(j.get('eps_hat', float('nan')), 4),
                         'ε̂lo': round(j.get('eps_lo', float('nan')), 4),
                         'ε̂hi': round(j.get('eps_hi', float('nan')), 4),
                         'тип': j.get('type_pred'),
                         **{f'p({k})': round(v, 3) for k, v in tp.items()},
                         'підозрілих кластерів': j.get('n_suspicious_clusters', '—')})
        A(_md_table(pd.DataFrame(rows)))
        for p in diags:
            sc = p.parent / 'suspicious_clusters.csv'
            if sc.exists():
                t = _read_csv(sc)
                sig = t[t['significant']] if 'significant' in t.columns else t
                if len(sig):
                    A(f'\n### Підозрілі хімічні кластери: {p.parent.name}\n')
                    A(_md_table(sig, ['cluster', 'size', 's_mean', 'p_adj', 'enrichment',
                                      'mcs_smarts', 'pains_alert'], n=10))

    figs = make_figures(paths)
    if figs:
        A('\n## 8. Графіки\n')
        for f in figs:
            A(f'![{f.stem}](figures/{f.name})\n')

    A('\n## 9. Відтворюваність (п. 2.4.2)\n')
    A('```json\n' + json.dumps(env_versions(), indent=2) + '\n```\n')
    A(f'\nЗерно генераторів випадкових чисел: `{cfg["seed"]}`.\n')

    out = paths.reporting / 'REPORT.md'
    out.write_text('\n'.join(L), encoding='utf-8')
    return out
