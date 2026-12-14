"""Курація панелі аналізів гепатотоксичності та побудова власних наборів (ADR-0004).

Пошук за ключовими словами в PubChem дає 4590 аналізів, і переважна більшість із
них **не вимірює пошкодження печінки**, хоч і згадує печінкову клітинну лінію.
Серед найбільших за покриттям:

  * контролі автофлуоресценції сполук у HepG2 (AID 720674-720687) — артефактні
    контролі самого скринінгу, частка «активних» 0,1-0,4 %;
  * агонізм і антагонізм ядерних рецепторів AhR, CAR, PXR у HepG2 — це
    сигнальні події, а не ушкодження: сполука-агоніст не є гепатотоксичною;
  * нульові точки часу (`- 0 hour`) — базові виміри до дії сполуки;
  * аналізи з печінковими мікросомами (p53, AChE) — печінка тут лише джерело
    ферментів метаболізму, ендпойнт стосується іншої тканини.

Тому панель відбирається за **явними критеріями**, а не за розміром. Критерії
нижче наведено як код, щоб відбір був відтворюваним і перевірним.

Критерії включення (потрібні ВСІ):
  1) контекст печінки: HepG2 | HepaRG | hepatocyte | liver | hepatic;
  2) ендпойнт ушкодження або життєздатності: cytotoxicity | viability |
     cell loss | cell death | caspase | apoptosis | mitochondrial membrane
     potential | LDH | ATP content | CellTox;
  3) достатнє покриття: n_scored >= min_scored;
  4) неперекошена активність: active_rate у [min_rate, max_rate] — аналіз, у
     якому активні 0,2 % або 95 % сполук, не несе інформації для консенсусу.

Критерії виключення (достатньо ОДНОГО):
  autofluorescence | auto fluorescence | counter screen | counterscreen |
  agonist | antagonist | receptor | luciferase | microsomes | нульова точка часу
  (`- 0 hour`, `_00hr_`) | promoter | reporter | binding | inhibitors of | phenotype
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Контекст печінки за назвою. Крім прямих згадок клітинної лінії, враховано
# префікси відомих серій, які проводяться на печінкових клітинах, але не
# називають лінію в назві аналізу: TOX21_MMP* і TOX21_CASP3* виконано на HepG2,
# LTEA_* — на HepaRG, APR_* (Apredica) та ATG_* (Attagene) — на HepG2.
LIVER_CONTEXT = re.compile(
    r'hepg2|heparg|hepatocyt|\bliver\b|hepatic|huh7|hep3b|hepatoblastoma|'
    r'tox21_mmp|tox21_casp3|^ltea_|^apr_|^atg_', re.I)

INJURY_ENDPOINT = re.compile(
    r'cytotox|viabilit|cell\s*loss|cell\s*death|caspase|apopto|'
    r'mitochondrial\s+membrane\s+potential|\bmmp\b|\bldh\b|lactate\s+dehydrogenase|'
    r'atp\s+content|celltox|\bxtt\b|\bmtt\b|necro|steato|cholestas|bile\s+salt', re.I)

EXCLUDE = re.compile(
    r'autofluorescen|auto\s*fluorescen|counter[\s-]*screen|counterscreen|'
    r'agonis|antagonis|receptor|luciferase|microsome|-\s*0\s*hour|'
    r'promoter|reporter|\bbinding\b|inhibitors\s+of|\bphenotype\b|'
    # нульові точки часу — базові виміри до дії сполуки (у назвах Tox21: _00hr_)
    r'_00hr|00hr_viability|\b0\s*hr\b', re.I)

# механістичні групи: панель розбивається на незалежні за механізмом піднабори
MECHANISMS: dict[str, re.Pattern] = {
    'mito': re.compile(r'mitochondrial|\bmmp\b', re.I),
    'apoptosis': re.compile(r'caspase|apopto', re.I),
    'membrane': re.compile(r'celltox|\bldh\b|lactate\s+dehydrogenase|cell\s*loss', re.I),
    'viability': re.compile(r'viabilit|\bxtt\b|\bmtt\b|atp\s+content|realtime-glo', re.I),
}


def curate(catalog: pd.DataFrame, min_scored: int = 1000,
           min_rate: float = 0.01, max_rate: float = 0.60,
           drop_summary: bool = True) -> pd.DataFrame:
    """Застосовує критерії відбору до каталогу; повертає панель із причинами."""
    c = catalog.copy()
    c['name'] = c['name'].fillna('')
    c['has_liver'] = c['name'].str.contains(LIVER_CONTEXT)
    c['has_injury'] = c['name'].str.contains(INJURY_ENDPOINT)
    c['excluded_by'] = c['name'].str.extract(f'({EXCLUDE.pattern})', flags=re.I)[0]
    c['is_summary'] = c['name'].str.contains(r':\s*summary\s*$', case=False, regex=True)

    keep = (c['has_liver'] & c['has_injury'] & c['excluded_by'].isna()
            & (c['n_scored'] >= min_scored)
            & c['active_rate'].between(min_rate, max_rate))
    if drop_summary:
        # зведені записи дублюють окремі аналізи тієї ж серії
        keep &= ~c['is_summary']
    c['selected'] = keep

    c['mechanism'] = 'other'
    for mech, rx in MECHANISMS.items():
        c.loc[c['selected'] & c['name'].str.contains(rx) & (c['mechanism'] == 'other'),
              'mechanism'] = mech
    return c.sort_values(['selected', 'n_scored'], ascending=[False, False])


# ------------------------------------------------- агрегація розмітки панелі

def dawid_skene(R: np.ndarray, n_iter: int = 60, tol: float = 1e-6,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Агрегація розмітки за моделлю Девіда-Скіна (EM).

    `R` — матриця (n сполук x k аналізів) зі значеннями {0, 1, nan}.

    Проста частка активних аналізів припускає, що всі аналізи однаково надійні.
    Для панелі це явно не так: аналізи різняться платформою, тривалістю дії та
    чутливістю, тому їхні помилки мають різні рівні. Модель Девіда-Скіна оцінює
    для кожного аналізу власну матрицю плутанини і зважує його голос відповідно
    до оціненої надійності. Це усталений метод агрегації розмітки від кількох
    неідеальних джерел.

    Повертає (апостеріорна ймовірність активності сполуки,
              чутливість кожного аналізу, специфічність кожного аналізу).
    """
    obs = ~np.isnan(R)
    n, k = R.shape
    X = np.nan_to_num(R, nan=0.0)

    # початкове наближення — проста частка активних
    with np.errstate(invalid='ignore'):
        q = np.where(obs.sum(1) > 0, np.nansum(R, axis=1) / np.maximum(obs.sum(1), 1), 0.5)
    q = np.clip(q, 0.02, 0.98)

    sens = np.full(k, 0.8)
    spec = np.full(k, 0.8)
    prior = float(q.mean())

    for _ in range(n_iter):
        q_old = q.copy()
        # M-крок: надійність кожного аналізу за поточними апостеріорними оцінками
        w = obs.astype(float)
        tp = (w * X * q[:, None]).sum(0)
        pos = (w * q[:, None]).sum(0)
        tn = (w * (1 - X) * (1 - q)[:, None]).sum(0)
        neg = (w * (1 - q)[:, None]).sum(0)
        sens = np.clip((tp + 1.0) / (pos + 2.0), 0.02, 0.98)
        spec = np.clip((tn + 1.0) / (neg + 2.0), 0.02, 0.98)
        prior = float(np.clip(q.mean(), 0.01, 0.99))

        # E-крок: логарифмічні шанси активності за голосами всіх аналізів
        l1 = np.log(prior) + (w * (X * np.log(sens) + (1 - X) * np.log(1 - sens))).sum(1)
        l0 = np.log(1 - prior) + (w * (X * np.log(1 - spec) + (1 - X) * np.log(spec))).sum(1)
        m = np.maximum(l1, l0)
        q = np.exp(l1 - m) / (np.exp(l1 - m) + np.exp(l0 - m))

        if np.abs(q - q_old).max() < tol:
            break
    return q, sens, spec


def panel_to_matrix(long: pd.DataFrame) -> tuple[np.ndarray, list[int], list[str]]:
    """Довга таблиця (cid, assay, active) -> матриця сполуки x аналізи."""
    wide = long.pivot_table(index='cid', columns='assay', values='active', aggfunc='max')
    return wide.to_numpy(dtype=float), wide.index.tolist(), wide.columns.tolist()


def consensus_table(long: pd.DataFrame, smiles: pd.Series,
                    min_assays: int = 3, hi: float = 0.75,
                    lo: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Зводить панель у набір із мітками та мірами неузгодженості.

    Мітка призначається за апостеріорною ймовірністю моделі Девіда-Скіна:
    > `hi` — позитивна, < `lo` — негативна, між ними — неоднозначна
    (діагностичний піднабір, що не входить у навчання, за аналогією з
    категорією Ambiguous у DILIrank).
    """
    R, cids, assays = panel_to_matrix(long)
    n_tested = (~np.isnan(R)).sum(1)
    keep = n_tested >= min_assays
    R, cids = R[keep], [c for c, k in zip(cids, keep) if k]
    n_tested = n_tested[keep]

    q, sens, spec = dawid_skene(R)
    n_active = np.nansum(R, axis=1)
    frac = n_active / np.maximum(n_tested, 1)
    # міжаналізна розбіжність: частка незгодних пар аналізів для сполуки
    disagreement = 2 * frac * (1 - frac) * n_tested / np.maximum(n_tested - 1, 1)

    label = np.where(q > hi, 1.0, np.where(q < lo, 0.0, np.nan))
    tab = pd.DataFrame({
        'cid': cids,
        'name': [f'CID{c}' for c in cids],
        'smiles': [smiles.get(c) for c in cids],
        'label': label,
        'label_raw': np.round(q, 4),
        'ambiguous': np.isnan(label),
        'n_tested': n_tested,
        'n_active': n_active,
        'active_fraction': np.round(frac, 4),
        'disagreement': np.round(disagreement, 4),
        'confidence': np.round(np.abs(q - 0.5) * 2, 4),
    })
    tab = tab[tab['smiles'].notna()].reset_index(drop=True)
    rel = pd.DataFrame({'assay': assays, 'sensitivity': np.round(sens, 4),
                        'specificity': np.round(spec, 4),
                        'n_compounds': (~np.isnan(R)).sum(0)})
    return tab, rel.sort_values('sensitivity', ascending=False)


def confidence_subsets(tab: pd.DataFrame, min_assays: int = 5,
                       hi_conf: float = 0.9) -> dict[str, pd.DataFrame]:
    """Розшарування набору за впевненістю консенсусу.

    Апостеріорна ймовірність моделі Девіда-Скіна дає природну міру того,
    наскільки узгоджено аналізи висловилися про сполуку. Два крайні піднабори
    корисні по-різному:

    * `high_confidence` — сполуки, перевірені достатньою кількістю аналізів,
      щодо яких консенсус майже одностайний. Їхні мітки найближчі до «чистих»,
      тому піднабір придатний як еталон;
    * `contested` — сполуки з найбільшою міжаналізною розбіжністю. Це
      природний перелік кандидатів на помилкову мітку, отриманий **без участі**
      розробленої системи, тому придатний для незалежної перевірки рейтингу sᵢ.
    """
    t = tab[tab['label'].notna()].copy()
    hi = t[(t['n_tested'] >= min_assays) & (t['confidence'] >= hi_conf)]
    lo = t.nlargest(max(len(t) // 10, 1), 'disagreement')
    return {'high_confidence': hi.reset_index(drop=True),
            'contested': lo.reset_index(drop=True)}


def empirical_epsilon(tab: pd.DataFrame) -> dict[str, float]:
    """Незалежна оцінка рівня шуму панелі за міжаналізною розбіжністю.

    Якщо кожен аналіз помиляється незалежно з імовірністю ε, частка незгодних
    пар оцінює 2ε(1 − ε). Розв'язання цього рівняння дає оцінку ε, яку
    отримано **без участі розробленої системи**, тому вона придатна як
    незалежна перевірка ε̂ (п. 1.3 плану).
    """
    d = float(tab.loc[tab['label'].notna(), 'disagreement'].mean())
    eps = float((1.0 - np.sqrt(max(1.0 - 2.0 * d, 0.0))) / 2.0)
    return {'mean_pairwise_disagreement': d, 'implied_epsilon': eps,
            'n_compounds': int(tab['label'].notna().sum())}


# ------------------------------------------------------- побудова наборів з панелі

def fetch_panel(paths, panel: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Вивантажує активності всіх аналізів панелі у довгу таблицю.

    Вивантаження кешується у шар 00_external, тому повторний запуск не залежить
    від мережі (ADR-0001, правило незмінних вивантажень).
    """
    from .pubchem_assays import _normalize, fetch_assay

    cache = Path(paths.external) / 'pubchem_assays'
    frames, stats = [], []
    for _, row in panel.iterrows():
        aid = int(row['aid'])
        name = f"{row['mechanism']}__{aid}"
        df = fetch_assay(aid, cache)
        if df is None:
            if verbose:
                print(f'[panel] AID {aid}: не завантажено', flush=True)
            continue
        norm, st = _normalize(df, aid, name)
        if len(norm):
            norm['mechanism'] = row['mechanism']
            frames.append(norm)
            stats.append({'aid': aid, 'assay': name, 'mechanism': row['mechanism'],
                          'rows': st.rows, 'active': st.active, 'inactive': st.inactive,
                          'inconclusive': st.inconclusive})
        if verbose:
            print(f'[panel] AID {aid} ({row["mechanism"]}): {st.rows} записів, '
                  f'{st.active} активних', flush=True)
    if not frames:
        raise RuntimeError('no panel assay was downloaded')
    long = pd.concat(frames, ignore_index=True)
    pd.DataFrame(stats).to_csv(Path(paths.interim) / 'panel_fetch_stats.csv', index=False)
    return long


def build_from_panel(paths, panel: pd.DataFrame, min_assays_full: int = 5,
                     min_assays_mech: int = 2, verbose: bool = True) -> dict[str, dict]:
    """Будує повний консенсусний набір і механістичні піднабори.

    * `hepatox_pc2` — консенсус усієї панелі (сполука має бути перевірена щонайменше
      в `min_assays_full` аналізах);
    * `panel_<механізм>` — окремий набір на кожну механістичну групу. Групи
      вимірюють різні типи ушкодження (мітохондріальна дисфункція, порушення
      мембрани, апоптоз, життєздатність), тому дають **різні ендпойнти** на
      тому самому хімічному просторі — це незалежні набори за розміткою,
      потрібні для схеми перевірки з більшою кількістю груп (ADR-0004).
    """
    from .pubchem_assays import fetch_cid_smiles

    long = fetch_panel(paths, panel, verbose=verbose)

    # SMILES: спершу ті, що постачаються разом з активностями, решта — за CID
    smi = long.dropna(subset=['smiles']).groupby('cid')['smiles'].first()
    all_cids = long['cid'].unique().tolist()
    missing = [c for c in all_cids if c not in smi.index]
    if missing:
        if verbose:
            print(f'[panel] доповнюю SMILES для {len(missing)} сполук', flush=True)
        extra = fetch_cid_smiles(missing, Path(paths.interim) / 'pubchem_cid_smiles.json')
        smi = pd.concat([smi, pd.Series(extra)])
    smi = smi[~smi.index.duplicated()]

    out: dict[str, dict] = {}
    jobs = [('hepatox_pc2', long, min_assays_full)]
    for mech in sorted(long['mechanism'].unique()):
        sub = long[long['mechanism'] == mech]
        if sub['assay'].nunique() >= 2:
            jobs.append((f'panel_{mech}', sub, min_assays_mech))

    for name, part, min_a in jobs:
        tab, rel = consensus_table(part, smi, min_assays=min_a)
        tab.to_csv(Path(paths.raw) / f'{name}.csv', index=False)
        if name == 'hepatox_pc2':
            for sub_name, sub in confidence_subsets(tab).items():
                sub.to_csv(Path(paths.interim) / f'{name}_{sub_name}.csv', index=False)
                if verbose:
                    print(f'[{name}] піднабір {sub_name}: {len(sub)} сполук, '
                          f'{int((sub["label"] == 1).sum())} позитивних', flush=True)
        rel.to_csv(Path(paths.interim) / f'{name}_assay_reliability.csv', index=False)
        eps = empirical_epsilon(tab)
        out[name] = {'n': len(tab), 'n_labeled': int(tab['label'].notna().sum()),
                     'pos': int((tab['label'] == 1).sum()),
                     'neg': int((tab['label'] == 0).sum()),
                     'ambiguous': int(tab['ambiguous'].sum()),
                     'n_assays': int(part['assay'].nunique()), **eps}
        if verbose:
            print(f'[{name}] {len(tab)} сполук, {out[name]["n_labeled"]} з міткою '
                  f'({out[name]["pos"]}+/{out[name]["neg"]}-), '
                  f'{part["assay"].nunique()} аналізів, ε₀ ≈ {eps["implied_epsilon"]:.4f}',
                  flush=True)
    return out
