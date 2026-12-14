"""Злиття клінічних джерел в один корпус (ADR-0006).

Чотири «клінічні набори» — DILIrank, DILIrank2, DILIst і вибірка Liew — не є
чотирма незалежними наборами. Виміряний перетин за канонічною структурою
становить 66-99 % (`overlap_matrix.csv`): це один і той самий корпус сполук із
чотирма розмітками, а не чотири вибірки.

Наслідок для перевірки був прихований і серйозний. За схемою `lodo_oe` з
навчальної частини вилучаються набори, чий перетин із відкладеним перевищує
поріг. Відкладаючи будь-який клінічний набір, ми тим самим вилучали **всі
інші клінічні** — і метамодель навчалася винятково на інструментальних шардах.
Чотири з десяти розбиттів насправді вимірювали перенесення між доменами, а не
на новий набір, і саме вони давали MAE 0,148 проти 0,036 на решті.

Тому клінічні джерела зводяться в один корпус, який далі ділиться на
каркасно-незалежні шарди — рівно так, як уже зроблено з великими
інструментальними наборами. Шард клінічного корпусу не має спільних каркасів
Беміса-Мурко з іншими шардами, тому відкладення одного шарда лишає в навчанні
клінічну хімію, не лишаючи в ній відкладених сполук.

Правило зведення мітки
----------------------
Мітка сполуки — **проста більшість** серед джерел, що її розмічають.
Узгодженість висока: 89 % сполук розмічено одностайно. Нічия (5,8 %) означає
відсутність консенсусу між джерелами; такі сполуки позначаються `ambiguous` і
далі вилучаються тим самим механізмом, яким п. 2.1.4 вилучає категорію
Ambiguous із DILIrank. Вилучення тут не косметичне: базовий набір за задумом
(п. 2.1.6) вважається приблизно чистим еталоном, у який шум вноситься
керовано, а сполука без консенсусу джерел цій ролі не відповідає.

Зведення **не замінює** вихідні набори: вони лишаються в шарі 03_primary і
використовуються в діагностиці реальних наборів (п. 4.5). Змінюється лише те,
що саме слугує базовим набором для породження мета-прикладів.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...core import Cfg, Paths

# Джерела корпусу в порядку спадання пріоритету. Порядок використовується лише
# для вибору представницької назви та SMILES сполуки, але **не** для зведення
# мітки: мітка визначається більшістю, а нічия вилучається.
CLINICAL_SOURCES: tuple[str, ...] = ('dilirank', 'dilist', 'dilirank2', 'liew')

CORPUS_NAME = 'clinical'


def _load(paths: Paths, name: str) -> pd.DataFrame | None:
    src = paths.primary / f'{name}.parquet'
    if not src.exists():
        return None
    df = pd.read_parquet(src)
    df = df[df['label'].notna() & df['inchikey'].notna()].copy()
    if 'ambiguous' in df.columns:
        df = df[~df['ambiguous'].fillna(False).astype(bool)]
    df['label'] = df['label'].astype(int)
    df['source'] = name
    return df


def build(cfg: Cfg, paths: Paths, sources: tuple[str, ...] = CLINICAL_SOURCES) -> pd.DataFrame:
    """Зводить клінічні джерела в `03_primary/clinical.parquet`.

    Повертає зведену таблицю в тому самому контракті, що й решта таблиць шару
    03_primary, тому `prepare_table` ділить її на шарди без жодних змін.
    """
    frames = [f for f in (_load(paths, s) for s in sources) if f is not None]
    if not frames:
        raise FileNotFoundError('not one clinical source is present in layer 03_primary')
    all_rows = pd.concat(frames, ignore_index=True)

    # одна мітка на пару (сполука, джерело): всередині джерела дублікати
    # канонічної структури зводяться більшістю того ж джерела
    per_source = (all_rows.groupby(['inchikey', 'source'])['label']
                  .mean().round().astype(int).reset_index())

    agg = per_source.groupby('inchikey')['label'].agg(['mean', 'size'])
    label = np.where(agg['mean'] > 0.5, 1, 0)
    tie = np.isclose(agg['mean'].to_numpy(), 0.5)

    # представник сполуки — рядок із найпріоритетнішого джерела, яке її містить
    order = {s: i for i, s in enumerate(sources)}
    all_rows['_prio'] = all_rows['source'].map(order).fillna(len(order))
    rep = (all_rows.sort_values('_prio')
           .drop_duplicates('inchikey')
           .set_index('inchikey')
           .loc[agg.index])

    out = pd.DataFrame({
        'name': rep['name'].astype(str).to_numpy(),
        'label_raw': [f"консенсус {m:.2f} з {int(k)} джерел"
                      for m, k in zip(agg['mean'], agg['size'])],
        'label': label,
        'ambiguous': tie,
        'smiles_raw': rep['smiles_raw'].astype(str).to_numpy()
        if 'smiles_raw' in rep.columns else rep['smiles'].astype(str).to_numpy(),
        'smiles': rep['smiles'].astype(str).to_numpy(),
        'inchikey': agg.index.to_numpy(),
        'dataset': CORPUS_NAME,
        'n_sources': agg['size'].to_numpy(),
    })
    out = out.sort_values('inchikey').reset_index(drop=True)
    out.to_parquet(paths.primary / f'{CORPUS_NAME}.parquet', index=False)
    return out


def summary(df: pd.DataFrame) -> dict:
    """Короткі характеристики корпусу — для таблиці розділу 4."""
    keep = ~df['ambiguous'].astype(bool)
    return {
        'сполук усього': int(len(df)),
        'без консенсусу (вилучено)': int(df['ambiguous'].sum()),
        'у корпусі': int(keep.sum()),
        'частка позитивних': round(float(df.loc[keep, 'label'].mean()), 4),
        'розмічено 1 джерелом': int((df['n_sources'] == 1).sum()),
        'розмічено 4 джерелами': int((df['n_sources'] == 4).sum()),
    }
