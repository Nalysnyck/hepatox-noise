"""Інструмент аудиту розмітки: підозрілі об'єкти та кластери з поясненням причин.

Перетворює результати діагностики (п. 2.3.4, п. 2.3.5) у форму, придатну для
практичної роботи куратора бази даних: ранжований перелік сполук із зазначенням
*чому* саме кожна з них викликає підозру, групування у хімічні кластери зі
структурними мотивами та сповіщеннями PAINS, рівні пріоритету для перегляду.

Пояснення причин. Ймовірність sᵢ отримується логістичною моделлю над ознаками
рівня прикладу (п. 2.3.4), тому внесок кожної ознаки в логіт обчислюється точно,
без апроксимацій: внесок = wⱼ · (xᵢⱼ − μⱼ) / σⱼ. Ознаки з найбільшим за модулем
внеском і подаються як причини, перекладені змістовними формулюваннями.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Змістовні формулювання для ознак рівня прикладу (п. 2.3.2). Формулювання
# адресовані куратору бази даних, тому мовою інтерфейсу, а не назвами ознак:
# «mean_aum» нічого не каже тому, хто вирішує долю конкретної мітки.
REASON_LABELS: dict[str, tuple[str, str]] = {
    'cl_margin': ('the ensemble confidently points to the opposite class',
                  'the ensemble confirms the assigned label'),
    'signed_conf': ('the ensemble prediction contradicts the label',
                    'the ensemble prediction agrees with the label'),
    'mean_aum': ('low area under the margin — the model never came to agree '
                 'with the label',
                 'high area under the margin — the label was learned steadily'),
    'mean_forgetting': ('forgotten and relearned many times during training',
                        'few forgetting events'),
    'mean_confidence': ('low confidence in the assigned class throughout training',
                        'high confidence in the assigned class'),
    'mean_variability': ('the prediction is unstable between epochs',
                         'the prediction is stable between epochs'),
    'mean_correctness': ('the example was rarely classified correctly',
                         'the example was classified correctly almost always'),
    'ens_var': ('the ensemble members disagree strongly about this example',
                'the ensemble members are unanimous'),
    'ens_vote_split': ('the models split their votes', 'the models voted alike'),
    'local_agreement': ('the label disagrees with the labels of structurally '
                        'similar compounds',
                        'the label agrees with the labels of structurally '
                        'similar compounds'),
    'loss_ens': ('large ensemble loss on this example', 'small ensemble loss'),
    'abs_resid': ('large prediction residual', 'small prediction residual'),
    'nn_sim_top': ('the compound has a very close structural analogue',
                   'the compound is structurally isolated from the rest of '
                   'the dataset'),
}

TIER_LABELS = {'high': 'high priority', 'medium': 'medium priority',
               'low': 'low priority'}


def feature_contributions(inst: pd.DataFrame, model) -> tuple[np.ndarray, list[str]]:
    """Внески ознак у логіт логістичної моделі для кожного прикладу.

    Повертає матрицю (n, d) внесків та перелік назв ознак. Якщо модель навчена
    окремо за типами шуму, береться варіант `ALL`, щоб пояснення не залежало від
    оціненого типу (сам тип наводиться в діагностиці окремо).
    """
    from ..models.meta.instance import build_instance_features

    X, cols = build_instance_features(inst)
    key = 'ALL' if 'ALL' in getattr(model, 'models', {}) else next(iter(model.models), None)
    if key is None:
        return np.zeros((len(inst), len(cols))), cols
    mu, sd = model.scalers[key]
    w = np.asarray(model.models[key].coef_).ravel()
    d = min(len(w), X.shape[1], len(mu))
    return ((X[:, :d] - mu[:d]) / sd[:d]) * w[:d], cols[:d]


def top_reasons(contrib_row: np.ndarray, cols: list[str], top: int = 3) -> list[str]:
    """Найвагоміші причини підозри для одного прикладу."""
    order = np.argsort(-contrib_row)          # найбільший позитивний внесок у «шумність»
    out: list[str] = []
    for j in order[:top]:
        if contrib_row[j] <= 0:
            break
        name = cols[j]
        pos, _ = REASON_LABELS.get(name, (name, name))
        out.append(pos)
    if not out:
        out.append('a sum of weak signals with no single dominant one')
    return out


def assign_tiers(s: np.ndarray, eps_hat: float) -> np.ndarray:
    """Рівні пріоритету перегляду.

    Межа високого пріоритету задається оціненим рівнем шуму: саме ⌈ε̂·n⌉ сполук
    система вважає найімовірніше хибно розміченими, тому цей обсяг і виноситься
    на першочерговий перегляд. Середній пріоритет — наступні стільки ж.
    """
    n = len(s)
    k = int(np.ceil(max(eps_hat, 0.0) * n))
    order = np.argsort(-s)
    tiers = np.array(['low'] * n, dtype=object)
    tiers[order[:k]] = 'high'
    tiers[order[k:2 * k]] = 'medium'
    return tiers


def build_audit(inst: pd.DataFrame, smiles: list[str], eps_hat: float,
                instance_model=None, clusters: np.ndarray | None = None,
                clusters_tab: pd.DataFrame | None = None,
                top_reasons_n: int = 3) -> pd.DataFrame:
    """Ранжований перелік підозрілих об'єктів із причинами та пріоритетом."""
    df = pd.DataFrame({
        'cid': inst['cid'].values if 'cid' in inst else np.arange(len(inst)),
        'smiles': smiles,
        'label': inst['label'].astype(int).values,
        's_noisy': inst['s_noisy'].to_numpy(dtype=float) if 's_noisy' in inst
        else inst['loss_ens'].to_numpy(dtype=float),
    })
    for c in ('ens_mean_prob', 'ens_var', 'local_agreement', 'mean_aum',
              'mean_forgetting', 'loss_ens'):
        if c in inst.columns:
            df[c] = inst[c].to_numpy(dtype=float)
    df['tier'] = assign_tiers(df['s_noisy'].to_numpy(), eps_hat)
    df['rank'] = df['s_noisy'].rank(ascending=False, method='first').astype(int)
    # напрямок виправлення: яку мітку пропонує ансамбль
    if 'ens_mean_prob' in df.columns:
        df['suggested_label'] = (df['ens_mean_prob'] >= 0.5).astype(int)
        df['label_flip'] = df['suggested_label'] != df['label']
    if instance_model is not None:
        contrib, cols = feature_contributions(inst, instance_model)
        df['reasons'] = [' • '.join(top_reasons(contrib[i], cols, top_reasons_n))
                         for i in range(len(df))]
    else:
        df['reasons'] = ''
    if clusters is not None:
        df['cluster'] = clusters
        if clusters_tab is not None and len(clusters_tab):
            sig = clusters_tab[clusters_tab.get('significant', False) == True]  # noqa: E712
            sig_ids = set(sig['cluster'].astype(int)) if len(sig) else set()
            df['in_suspicious_cluster'] = df['cluster'].isin(sig_ids)
            motif = dict(zip(clusters_tab['cluster'].astype(int),
                             clusters_tab.get('mcs_smarts', pd.Series(dtype=str))))
            pains = dict(zip(clusters_tab['cluster'].astype(int),
                             clusters_tab.get('pains_alert', pd.Series(dtype=str))))
            df['cluster_motif'] = df['cluster'].map(motif).fillna('')
            df['cluster_pains'] = df['cluster'].map(pains).fillna('')
    return df.sort_values('s_noisy', ascending=False).reset_index(drop=True)


def audit_summary(audit: pd.DataFrame, eps_hat: float) -> dict:
    """Зведення для картки аудиту."""
    out = {
        'n_compounds': int(len(audit)),
        'eps_hat': float(eps_hat),
        'n_high': int((audit['tier'] == 'high').sum()),
        'n_medium': int((audit['tier'] == 'medium').sum()),
        's_mean': float(audit['s_noisy'].mean()),
        's_p90': float(np.percentile(audit['s_noisy'], 90)),
    }
    if 'label_flip' in audit.columns:
        high = audit[audit['tier'] == 'high']
        out['n_flip_suggested'] = int(audit['label_flip'].sum())
        out['n_flip_suggested_high'] = int(high['label_flip'].sum())
    if 'in_suspicious_cluster' in audit.columns:
        out['n_in_suspicious_cluster'] = int(audit['in_suspicious_cluster'].sum())
    return out


# Палітра атомів для темного тла: стандартна палітра RDKit розрахована на білий
# фон і на темному стає нечитабельною. Відтінки підібрано світлішими, зі
# збереженням звичних асоціацій (азот — синій, кисень — червоний, сірка — жовта).
DARK_PALETTE = {
    -1: (0.88, 0.88, 0.86),   # типовий атом (елементи поза переліком)
    1: (0.88, 0.88, 0.86),    # H
    6: (0.88, 0.88, 0.86),    # C — має власний запис у палітрі RDKit,
                              # інакше вуглецевий скелет лишається чорним
    7: (0.42, 0.62, 0.93),    # N
    8: (0.93, 0.45, 0.45),    # O
    16: (0.90, 0.72, 0.25),   # S
    15: (0.93, 0.62, 0.35),   # P
    9: (0.45, 0.85, 0.60),    # F
    17: (0.40, 0.82, 0.55),   # Cl
    35: (0.85, 0.60, 0.40),   # Br
    53: (0.75, 0.55, 0.90),   # I
}


def mol_svg(smiles: str, width: int = 260, height: int = 190,
            highlight_smarts: str | None = None, dark: bool = True) -> str:
    """Зображення структури у SVG; за наявності мотиву він підсвічується."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Draw import rdMolDraw2D

    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ''
    hl_atoms: list[int] = []
    hl_bonds: list[int] = []
    if highlight_smarts:
        patt = Chem.MolFromSmarts(highlight_smarts)
        if patt is not None:
            match = m.GetSubstructMatch(patt)
            hl_atoms = list(match)
            for b in m.GetBonds():
                if b.GetBeginAtomIdx() in hl_atoms and b.GetEndAtomIdx() in hl_atoms:
                    hl_bonds.append(b.GetIdx())
    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = d.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.6
    if dark:
        opts.updateAtomPalette(DARK_PALETTE)
        opts.setHighlightColour((0.20, 0.62, 0.45))
    else:
        opts.setHighlightColour((0.55, 0.85, 0.72))
    rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=hl_atoms,
                                       highlightBonds=hl_bonds)
    d.FinishDrawing()
    return d.GetDrawingText()


def save_audit(out_dir: Path, audit: pd.DataFrame, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit.to_parquet(out_dir / 'audit.parquet', index=False)
    cols = [c for c in ('rank', 'tier', 'cid', 'smiles', 'label', 'suggested_label',
                        's_noisy', 'reasons', 'cluster', 'in_suspicious_cluster',
                        'cluster_motif', 'cluster_pains') if c in audit.columns]
    audit[cols].to_csv(out_dir / 'audit.csv', index=False)
    (out_dir / 'audit_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
