"""Noise Injection Layer: генератор синтетичного шуму (п. 2.3.1).

Три механізми: SYM (симетричний), ASYM (спрямований), STRUCT (структурований).
Усі три реалізовано з *точним* числом перевернутих міток m = round(eps*n), тому
за однакового заданого рівня шуму частка перевернутих міток у трьох типах
збігається до одного прикладу — ключова вимога п. 2.3.1.

Контракт Noise Injection -> Ensemble (п. 2.4.1): зашумлена копія таблиці,
маска істинної зашумленості та метадані породження (тип, рівень, параметри, зерно).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .clusters import get_clusters

NOISE_TYPES = ('SYM', 'ASYM', 'STRUCT', 'IDN')


@dataclass
class NoisySpec:
    """Метадані породження одного мета-прикладу."""

    dataset: str
    noise_type: str          # SYM | ASYM | STRUCT | CLEAN
    eps_nominal: float
    repeat: int
    seed: int
    params: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f'{self.dataset}__{self.noise_type}__{self.eps_nominal:.3f}__r{self.repeat}'

    @property
    def uid(self) -> str:
        h = hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]
        return f'{self.key}__{h}'


@dataclass
class NoisyCopy:
    spec: NoisySpec
    y_obs: np.ndarray            # спостережувані (зашумлені) мітки
    y_true: np.ndarray           # істинні мітки (відомі за побудовою)
    mask: np.ndarray             # bool: мітка спотворена
    eps_actual: float
    extra: dict = field(default_factory=dict)

    def to_frame(self, table: pd.DataFrame) -> pd.DataFrame:
        out = table.copy()
        out['label_true'] = self.y_true
        out['label'] = self.y_obs
        out['is_noisy'] = self.mask
        return out


def _flip_exact(rng: np.random.Generator, weights: np.ndarray, m: int) -> np.ndarray:
    """Обирає рівно m індексів без повторень з імовірностями, пропорційними weights."""
    n = len(weights)
    m = int(min(max(m, 0), n))
    if m == 0:
        return np.zeros(n, dtype=bool)
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 1e-12, None)
    # вибір без повторень за схемою Ефраймідсона-Спіракіса (exponential sort trick)
    keys = rng.exponential(size=n) / w
    idx = np.argsort(keys)[:m]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def inject_symmetric(y: np.ndarray, eps: float, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Кожна мітка перевертається незалежно з однаковою ймовірністю eps."""
    m = int(round(eps * len(y)))
    mask = _flip_exact(rng, np.ones(len(y)), m)
    return mask, {}


#: Напрямок асиметрії. Два режими, і їх треба називати, а не мати на увазі.
#:
#: `neg_more` — негативна мітка спотворюється частіше, тобто частішим є
#: перехід 0 -> 1 від еталонної мітки до спостережуваної. Спостережуваний
#: набір приписує гепатотоксичність там, де еталон її не фіксує.
#:
#: `pos_more` — дзеркальний режим: частішим є перехід 1 -> 0, тобто
#: гепатотоксична сполука в спостережуваному наборі записана як безпечна.
#: Це режим недовиявлення клінічних випадків.
ASYM_DIRECTIONS = ('neg_more', 'pos_more')


def inject_asymmetric(y: np.ndarray, eps: float, rng: np.random.Generator,
                      kappa: float, direction: str = 'neg_more'
                      ) -> tuple[np.ndarray, dict]:
    """Асиметричний шум: один клас спотворюється в kappa разів частіше.

    Ймовірності переходу. Нехай r⁺ і r⁻ — частки позитивного й негативного
    класів у еталонній розмітці, а p⁺ і p⁻ — ймовірності перевертання мітки
    відповідного класу. Загальний рівень шуму є зваженим середнім
    eps = r⁺·p⁺ + r⁻·p⁻, і при p⁻ = kappa·p⁺ звідси

        p⁺ = eps / (r⁺ + kappa·r⁻),     p⁻ = kappa·p⁺      (режим neg_more)
        p⁻ = eps / (r⁻ + kappa·r⁺),     p⁺ = kappa·p⁻      (режим pos_more)

    У термінах переходів: p⁺ — ймовірність переходу 1 -> 0 (гепатотоксичну
    сполуку записано як безпечну), p⁻ — ймовірність переходу 0 -> 1.

    Який режим відповідає реальності. Мотивація «відсутність повідомлень не
    є доказом відсутності ефекту» описує **недовиявлення**: справжній стан —
    гепатотоксичність, а записано безпеку. У напрямку «еталон -> спостережуване»
    це перехід 1 -> 0, тобто режим `pos_more`. Режим `neg_more`, навпаки,
    моделює хибнопозитивні анотації — наприклад, приписування токсичності за
    непрямими сигналами або через інтерференцію сполуки з аналізом. Обидва
    режими реалістичні, але це **різні** механізми, і той, що породив
    мета-вибірку, має бути названий, а не виведений із мотивації.

    Межа допустимості. За високої асиметрії й малої частки рідкого класу
    вираз для p може перевищити одиницю; тоді ймовірність обрізається до
    одиниці, і фактичний зважений рівень виходить нижчим за заданий. Обрізання
    фіксується в метаданих полем `clipped`, щоб копію з неузгодженим рівнем
    можна було відрізнити, а не шукати в числах.
    """
    if direction not in ASYM_DIRECTIONS:
        raise ValueError(f'невідомий напрямок асиметрії: {direction}')
    n = len(y)
    r_pos = float((y == 1).mean())
    r_neg = 1.0 - r_pos
    if direction == 'neg_more':
        denom = r_pos + kappa * r_neg
        p_pos = eps / denom if denom > 0 else eps
        p_neg = kappa * p_pos
    else:
        denom = r_neg + kappa * r_pos
        p_neg = eps / denom if denom > 0 else eps
        p_pos = kappa * p_neg
    clipped = bool(p_pos > 1.0 or p_neg > 1.0)
    p_pos, p_neg = min(p_pos, 1.0), min(p_neg, 1.0)
    w = np.where(y == 1, p_pos, p_neg)
    m = int(round(eps * n))
    mask = _flip_exact(rng, w, m)
    return mask, {'kappa': float(kappa), 'direction': direction,
                  'p_pos': float(p_pos), 'p_neg': float(p_neg),
                  'p_1_to_0': float(p_pos), 'p_0_to_1': float(p_neg),
                  'r_pos': r_pos, 'clipped': clipped}


def inject_structured(y: np.ndarray, eps: float, rng: np.random.Generator,
                      clusters: np.ndarray, in_cluster_rate: float = 0.85,
                      in_cluster_share: float = 0.85) -> tuple[np.ndarray, dict]:
    """Шум концентрується у кількох кластерах структурно подібних сполук.

    Кроки (п. 2.3.1): (1) кластеризація хімічного простору; (2) ранжування кластерів
    за розміром і випадковий відбір підмножини серед найбільших так, щоб вона
    становила задану частку набору f_in = share*eps/in_rate; (3) усередині обраних
    кластерів мітки перевертаються з високою ймовірністю in_rate, поза ними — з
    набагато нижчою p_out, підібраною так, щоб інтегральний рівень шуму залишався
    рівним eps; (4) число перевернутих міток доводиться до точного значення.
    """
    n = len(y)
    f_in = min(in_cluster_share * eps / max(in_cluster_rate, 1e-9), 0.9)
    target_in = int(round(f_in * n))

    sizes = {int(c): int((clusters == c).sum()) for c in np.unique(clusters)}
    # ранжування за розміром; серед найбільших (топ-половина, але не менше 10) — випадковий відбір
    ranked = sorted(sizes.items(), key=lambda t: t[1], reverse=True)
    pool = [c for c, s in ranked if s >= 2]
    if not pool:
        pool = [c for c, _ in ranked]
    pool = pool[:max(10, len(pool) // 2)]
    rng.shuffle(pool)

    chosen: list[int] = []
    acc = 0
    for c in pool:
        if acc >= target_in:
            break
        chosen.append(c)
        acc += sizes[c]
    in_cluster = np.isin(clusters, chosen) if chosen else np.zeros(n, dtype=bool)
    f_in_actual = float(in_cluster.mean())

    p_out = (eps - f_in_actual * in_cluster_rate) / max(1.0 - f_in_actual, 1e-9)
    p_out = float(np.clip(p_out, 0.0, 1.0))
    w = np.where(in_cluster, in_cluster_rate, p_out)
    m = int(round(eps * n))
    mask = _flip_exact(rng, w, m)
    return mask, {'n_clusters_total': len(sizes), 'n_clusters_chosen': len(chosen),
                  'f_in': f_in_actual, 'in_cluster_rate': float(in_cluster_rate),
                  'p_out': p_out,
                  'in_cluster_flip_share': float(mask[in_cluster].sum() / max(mask.sum(), 1))}


def inject_instance_dependent(y: np.ndarray, eps: float, rng: np.random.Generator,
                              difficulty: np.ndarray,
                              tau: float = 0.15) -> tuple[np.ndarray, dict]:
    """Шум, залежний від прикладу: помилки концентруються біля межі класів.

    Мотивація. Симетричний шум — найменш реалістичний режим: у реальних наборах
    мітка помиляється не рівномірно, а саме там, де сполуку важко віднести до
    класу (межові випадки, суперечливі свідчення). Література про шум розмітки
    називає цей режим instance-dependent noise і вважає його основним практично
    значущим випадком.

    Реалізація. `difficulty` — міра близькості до межі класів, обчислена за
    моделлю, навченою на *чистих* мітках базового набору поза фолдою прикладу
    (див. `DatasetBundle.difficulty`). Вага перевертання зростає експоненційно з
    близькістю до межі: w = exp(difficulty / tau). Число перевернутих міток, як і
    в інших типах, доводиться до точного m = round(eps*n), тому рівень шуму
    порівнюваний між типами (вимога п. 2.3.1).

    Складність перетворюється на **ранг** у межах набору (0 — найвпевненіша
    сполука, 1 — найближча до межі), і вага обчислюється від рангу. Інакше
    різкість залежала б від того, наскільки впевнені прогнози в конкретному
    наборі: для добре відокремлюваного набору ваги різнилися б у десятки разів,
    а для погано відокремлюваного — майже не різнилися б, і той самий tau давав
    би різні режими шуму. Ранг робить силу ефекту однаковою для всіх наборів.

    Параметр tau задає різкість: малий tau -> шум майже виключно на межі,
    великий tau -> наближення до симетричного.
    """
    n = len(y)
    d = np.asarray(difficulty, dtype=float)
    if d.size != n or not np.isfinite(d).any():
        d = np.zeros(n)
    d = np.nan_to_num(d, nan=0.0)
    from scipy.stats import rankdata
    r = (rankdata(d) - 1) / max(n - 1, 1)          # ранг складності у [0, 1]
    w = np.exp(np.clip(r / max(tau, 1e-6), -50, 50))
    m = int(round(eps * n))
    mask = _flip_exact(rng, w, m)
    # діагностика: наскільки сильно шум зсунуто до межі порівняно з випадковим
    sel = r[mask] if mask.any() else np.array([0.0])
    return mask, {'tau': float(tau),
                  'mean_rank_flipped': float(sel.mean()),
                  'mean_difficulty_flipped': float(d[mask].mean()) if mask.any() else 0.0,
                  'mean_difficulty_all': float(d.mean()),
                  # за відсутності ефекту середній ранг зіпсованих міток = 0,5
                  'difficulty_lift': float(sel.mean() / 0.5)}


def make_noisy(bundle, spec: NoisySpec, clusters: np.ndarray | None = None,
               cfg_noise: dict | None = None) -> NoisyCopy:
    """Породжує одну зашумлену копію набору згідно зі spec."""
    cfg_noise = cfg_noise or {}
    rng = np.random.default_rng(spec.seed)
    y = bundle.y.copy()
    eps = float(spec.eps_nominal)

    if spec.noise_type == 'CLEAN' or eps <= 0:
        mask = np.zeros(len(y), dtype=bool)
        params: dict = {}
    elif spec.noise_type == 'SYM':
        mask, params = inject_symmetric(y, eps, rng)
    elif spec.noise_type == 'ASYM':
        kappa = spec.params.get('kappa')
        if kappa is None:
            kappa = float(rng.choice(cfg_noise.get('asym', {}).get('kappa_choices', [2, 3, 5])))
        direction = spec.params.get('asym_direction') or \
            cfg_noise.get('asym', {}).get('direction', 'neg_more')
        mask, params = inject_asymmetric(y, eps, rng, float(kappa),
                                         direction=str(direction))
    elif spec.noise_type == 'STRUCT':
        if clusters is None:
            raise ValueError('STRUCT noise requires precomputed clusters')
        sc = cfg_noise.get('struct', {})
        mask, params = inject_structured(
            y, eps, rng, clusters,
            in_cluster_rate=float(sc.get('in_cluster_rate', 0.85)),
            in_cluster_share=float(sc.get('in_cluster_share', 0.85)))
    elif spec.noise_type == 'IDN':
        ic = cfg_noise.get('idn', {})
        mask, params = inject_instance_dependent(
            y, eps, rng, bundle.difficulty, tau=float(ic.get('tau', 0.15)))
    else:
        raise ValueError(f'unknown noise type {spec.noise_type}')

    y_obs = np.where(mask, 1 - y, y)
    spec.params = {**spec.params, **params}
    return NoisyCopy(spec=spec, y_obs=y_obs, y_true=y, mask=mask,
                     eps_actual=float(mask.mean()),
                     extra={'delta_pos_rate': float(y_obs.mean() - y.mean())})


def noise_grid(cfg, dataset: str, seed0: int) -> list[NoisySpec]:
    """Сітка «рівень x тип x повторення» + еталонна чиста копія (eps = 0).

    Зерно кожного мета-прикладу визначається його місцем у *впорядкованій* сітці,
    тому не залежить від порядку обходу і від того, чи прогін переривався.

    За `noise.shuffle_grid` порядок обходу перемішується детерміновано. Це
    важливо для довгих прогонів: якщо генерацію перервано, уже обчислені
    мета-приклади рівномірно покривають усі типи та рівні шуму, а не містять
    лише перші типи сітки. Еталонна чиста копія завжди лишається першою — без неї
    не обчислюється профіль z₀, щодо якого нормуються всі ознаки.
    """
    clean = NoisySpec(dataset=dataset, noise_type='CLEAN', eps_nominal=0.0,
                      repeat=0, seed=seed0)
    noisy: list[NoisySpec] = []
    k = 1
    for rep in range(int(cfg.noise['repeats'])):
        for t in cfg.noise['types']:
            for eps in cfg.noise['levels']:
                noisy.append(NoisySpec(dataset=dataset, noise_type=t,
                                       eps_nominal=float(eps), repeat=rep,
                                       seed=seed0 + 1000 * k))
                k += 1
    if cfg.noise.get('shuffle_grid'):
        # зерно перемішування залежить від набору, щоб порядок не був однаковим;
        # hashlib, а не вбудований hash(), бо той для рядків різний у різних процесах
        h = int(hashlib.sha1(dataset.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng((h + int(seed0)) % (2 ** 32))
        rng.shuffle(noisy)
    return [clean] + noisy


def save_spec(path: Path, copy_: NoisyCopy) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**asdict(copy_.spec), 'eps_actual': copy_.eps_actual,
               'n_flipped': int(copy_.mask.sum()), **copy_.extra}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
