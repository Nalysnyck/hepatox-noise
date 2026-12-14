"""Верифікація генератора шуму (ключова вимога п. 2.3.1).

За однакового інтегрального рівня шуму три його типи мають бути нерозрізненними
за будь-якою тривіальною статистикою — часткою перевернутих міток чи зсувом
балансу класів. Модуль перевіряє це двома способами:

  1) прямою перевіркою точності відтворення заданого рівня шуму;
  2) навчанням класифікатора типу шуму *лише* на тривіальних статистиках —
     якщо збалансована точність такого класифікатора близька до випадкового
     вгадування за часткою перевернутих міток, вимога виконана.

Зсув балансу класів для спрямованого шуму є неустранним наслідком самої моделі
шуму, тому він додатково контролюється тим, що спостережувана частка позитивного
класу внесена до списку BLOCKLIST у meta/features.py і не подається метамоделі.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRIVIAL_COLS = ('eps_actual', 'delta_pos_rate', 'ds_pos_rate', 'n')

#: Тривіальні статистики, для обчислення яких потрібна **відома маска
#: перевертань**, тобто саме те, що метод має оцінити.
#:
#: `eps_actual` — частка перевернутих міток: це ціль, подана як ознака.
#: `delta_pos_rate` — зміна частки позитивного класу відносно еталонної
#: розмітки: вимагає знати еталонні мітки.
#:
#: Наслідок, який треба називати разом із будь-яким числом, обчисленим на
#: цьому наборі ознак: такий класифікатор **не є** альтернативним методом.
#: На реальному наборі цих величин немає. Його точність — верхня межа того,
#: скільки інформації про механізм лишилося в тривіальних величинах за умови,
#: що рівень шуму вже відомий, а не те, що дало б простіше рішення.
MASK_DEPENDENT_COLS = ('eps_actual', 'delta_pos_rate')

#: Тривіальні статистики, доступні на реальному наборі без еталонних міток:
#: частка позитивного класу у **спостережуваній** розмітці та обсяг набору.
OBSERVABLE_TRIVIAL_COLS = ('ds_pos_rate', 'n', 'ds_log_n', 'ds_mean_sim')


def level_fidelity(meta: pd.DataFrame) -> pd.DataFrame:
    """Чи однакова фактична частка перевернутих міток у трьох типів шуму."""
    df = meta[meta['noise_type'] != 'CLEAN']
    g = df.groupby(['noise_type', 'eps_nominal'])['eps_actual']
    out = g.agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
    out['abs_dev'] = (out['mean'] - out['eps_nominal']).abs()
    return out


def level_fidelity_summary(meta: pd.DataFrame) -> dict[str, float]:
    f = level_fidelity(meta)
    df = meta[meta['noise_type'] != 'CLEAN']
    spread = (df.groupby('eps_nominal')['eps_actual']
              .agg(lambda s: s.max() - s.min()))
    return {'max_abs_dev_from_nominal': float(f['abs_dev'].max()),
            'max_spread_across_types': float(spread.max()),
            'mean_spread_across_types': float(spread.mean())}


def _behavioural_cols(df: pd.DataFrame) -> list[str]:
    """Повний вектор поведінкових ознак — той самий, що й у метамоделі.

    Береться `candidate_columns`, а не власний перелік: інакше в порівняння
    потрапляли діагностичні стовпці генератора `struct_*`, які за побудовою
    ненульові лише для структурованого механізму. З ними збалансована
    точність сягала 0,94 — це була б міра протікання, а не якості ознак.
    """
    from ..features.selection import candidate_columns

    return candidate_columns(df)


def trivial_separability(meta: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Збалансована точність класифікації типу шуму за тривіальними статистиками.

    Оцінюється за схемою leave-one-dataset-out, як і основна метамодель.
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score

    df = meta[meta['noise_type'] != 'CLEAN'].copy()
    cols = [c for c in TRIVIAL_COLS if c in df.columns or f'abs_{c}' in df.columns]
    use = [c if c in df.columns else f'abs_{c}' for c in cols]
    rows = []
    for held in sorted(df['dataset'].unique()):
        te = df['dataset'] == held
        obs = [c for c in OBSERVABLE_TRIVIAL_COLS if c in df.columns]
        for name, variants in (('flip_rate_only', ['eps_actual']),
                               ('all_trivial', use),
                               # Третій набір — єдиний, що є на реальному
                               # наборі. Без нього порівняння з повним
                               # вектором ознак несправедливе на користь
                               # «тривіальних» статистик, бо дві з чотирьох
                               # із них вимагають знати відповідь.
                               ('observable_trivial', obs),
                               # Четвертий набір — повний вектор поведінкових
                               # ознак ансамблю. Він тут не для того, щоб
                               # показати його якість (це робить п. 4.3.4), а
                               # щоб порівняння «спостережувані тривіальні
                               # проти поведінкових» походило з одного
                               # артефакту за тим самим протоколом. Доти
                               # обидві половини цього порівняння міряли
                               # окремо, і зійтися вони могли лише випадково.
                               ('behavioural', _behavioural_cols(df))):
            vs = [v for v in variants if v in df.columns]
            X = df[vs].fillna(0.0).to_numpy()
            y = df['noise_type'].to_numpy()
            clf = RandomForestClassifier(n_estimators=200, random_state=seed,
                                         class_weight='balanced').fit(X[~te.values], y[~te.values])
            # Випадковий орієнтир усереднюється за 20 зернами. За одного
            # зерна стратифікований відгадувач дає помітно різні значення
            # (на цих даних від 0,19 до 0,31 залежно від зерна), і одиничне
            # значення подавалося в тексті як «випадковий рівень», тобто як
            # властивість задачі, а не як результат одного кидка.
            #
            # Теоретичний орієнтир для чотирьох класів — 0,25, і він тут
            # доречніший: збалансована точність усереднює повноту за класами,
            # тому для будь-якого відгадувача, незалежного від ознак, її
            # очікуване значення дорівнює 1/4. Емпіричне значення наведено
            # поряд, щоб було видно розкид.
            rnd = []
            for s_ in range(20):
                base = DummyClassifier(strategy='stratified',
                                       random_state=seed + s_).fit(
                    X[~te.values], y[~te.values])
                rnd.append(float(balanced_accuracy_score(
                    y[te.values], base.predict(X[te.values]))))
            rows.append({'held_out': held, 'feature_set': name,
                         'features': ','.join(vs),
                         'needs_mask': any(v in MASK_DEPENDENT_COLS
                                           or v.removeprefix('abs_')
                                           in MASK_DEPENDENT_COLS for v in vs),
                         'n_features': len(vs),
                         'bacc': float(balanced_accuracy_score(y[te.values],
                                                               clf.predict(X[te.values]))),
                         'bacc_random': float(np.mean(rnd)),
                         'bacc_random_std': float(np.std(rnd)),
                         'bacc_random_theoretical': 1.0 / len(set(y)),
                         })
    return pd.DataFrame(rows)


def struct_locality_check(meta: pd.DataFrame) -> pd.DataFrame:
    """Чи справді структурований шум локалізований: частка перевертань у кластерах."""
    df = meta[meta['noise_type'] == 'STRUCT']
    cols = [c for c in ('struct_f_in', 'struct_in_cluster_flip_share', 'struct_p_out',
                        'struct_n_clusters_chosen') if c in df.columns]
    if not cols:
        return pd.DataFrame()
    return df.groupby('eps_nominal')[cols].mean().reset_index()
