"""Розщеплене конформне прогнозування та шумостійкі корекції (п. 2.3.7).

Базова схема [23]: за калібрувальною вибіркою обчислюються показники невідповідності
s(x,y); поріг q̂ — ⌈(n_cal+1)(1−α)⌉-та порядкова статистика; передбачувальна множина
містить усі мітки з s(x,y) <= q̂.

Корекції на шум розмітки:
  * noise_inflation — явний коефіцієнт інфляції/дефляції покриття за відомою
    матрицею шуму M (підхід Sesia та ін. [33]): цільовий рівень коригується так,
    щоб покриття щодо *істинних* міток відповідало номінальному;
  * noise_aware_score — шумостійкий показник невідповідності через зв'язок функцій
    розподілу показників для чистих (Fc) та зашумлених (Fn) міток (Penso, Goldberger [34]).

Усі три підходи приймають параметри шуму як вхідні; система підставляє на це місце
власну оцінку ε̂ (або, у консервативному варіанті, верхню межу ε̂hi).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def noise_matrix(eps: float, kind: str = 'SYM', pos_rate: float = 0.5,
                 kappa: float = 1.0) -> np.ndarray:
    """Матриця шуму M[j, k] = P(спостережувана = k | істинна = j).

    Матриця є **класово-умовною**: вона описує ймовірність спотворення як
    функцію лише істинного класу. Для симетричного (SYM) і спрямованого (ASYM)
    шуму це точний опис механізму.

    Для структурованого (STRUCT) і залежного від прикладу (IDN) шуму виклик
    відбувається з kappa = 1, тобто матриця симетрична. Це не спрощення
    реалізації, а межа самої моделі: обидва механізми не віддають переваги
    жодному класу в середньому, але їхня ймовірність спотворення змінюється
    **від прикладу до прикладу** — від належності до кластера або від
    близькості до межі класів. Класово-умовна матриця такої залежності виразити
    не може в принципі.

    Практичний наслідок, який перевіряється в дослідженні поверхні (ADR-0005):
    методи корекції, побудовані на цій матриці, мають давати менший виграш на
    STRUCT та IDN, ніж на SYM та ASYM, навіть коли рівень шуму заданий точно.
    """
    if kind == 'SYM' or kappa == 1.0:
        p0 = p1 = eps
    else:
        denom = pos_rate + kappa * (1.0 - pos_rate)
        p1 = eps / max(denom, 1e-9)        # P(flip | y=1)
        p0 = kappa * p1                    # P(flip | y=0)
    p0, p1 = float(np.clip(p0, 0, 0.999)), float(np.clip(p1, 0, 0.999))
    return np.array([[1 - p0, p0], [p1, 1 - p1]])


def softmax_scores(p1: np.ndarray) -> np.ndarray:
    """Показник невідповідності s(x, y) = 1 − P̂(y | x) для бінарної задачі."""
    p1 = np.clip(np.asarray(p1, dtype=float), 0.0, 1.0)
    # s(x, 0) = 1 − P̂(0|x) = p1;  s(x, 1) = 1 − P̂(1|x) = 1 − p1
    return np.column_stack([p1, 1.0 - p1])


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """⌈(n+1)(1−α)⌉-та порядкова статистика показників невідповідності [23]."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return float('inf')
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float('inf')
    return float(s[k - 1])


@dataclass
class CPResult:
    name: str
    alpha_used: float
    q_hat: float
    coverage_true: float
    coverage_obs: float
    avg_set_size: float
    empty_rate: float
    singleton_rate: float


def _evaluate_sets(S: np.ndarray, q: float, y_true: np.ndarray,
                   y_obs: np.ndarray) -> tuple[float, float, float, float, float]:
    inset = S <= q                                   # (n, 2)
    n = len(y_true)
    cov_t = float(inset[np.arange(n), y_true].mean())
    cov_o = float(inset[np.arange(n), y_obs].mean())
    size = inset.sum(axis=1)
    return cov_t, cov_o, float(size.mean()), float((size == 0).mean()), float((size == 1).mean())


def split_conformal(p1_cal: np.ndarray, y_cal_obs: np.ndarray, p1_test: np.ndarray,
                    y_test_true: np.ndarray, y_test_obs: np.ndarray,
                    alpha: float = 0.1, name: str = 'naive') -> CPResult:
    """Наївний варіант: стандартне конформне прогнозування на зашумлених мітках [32]."""
    Sc = softmax_scores(p1_cal)
    scores = Sc[np.arange(len(y_cal_obs)), y_cal_obs]
    q = conformal_threshold(scores, alpha)
    St = softmax_scores(p1_test)
    cov_t, cov_o, size, empty, single = _evaluate_sets(St, q, y_test_true, y_test_obs)
    return CPResult(name, alpha, q, cov_t, cov_o, size, empty, single)


def flip_probability(M: np.ndarray, pos_rate: float = 0.5) -> float:
    """ρ = P(спостережувана мітка ≠ істинна) = Σ_j π_j (1 − M[j, j])."""
    pi = np.array([1.0 - pos_rate, pos_rate])
    return float((pi * (1.0 - np.diag(M))).sum())


def inflated_alpha(alpha: float, M: np.ndarray, pos_rate: float = 0.5) -> float:
    """Коригування цільового рівня за матрицею шуму (коефіцієнт інфляції/дефляції [33]).

    Для бінарної задачі й одноелементної передбачувальної множини C = {c}
    зв'язок покриттів щодо спостережуваної та істинної мітки має вигляд
        c_obs = ρ + (1 − 2ρ) · c_true,
    де ρ — ймовірність розбіжності міток. Звідси необхідне покриття щодо
    спостережуваних міток, яке забезпечує 1 − α щодо істинних:
        c_obs^req = (1 − α)(1 − 2ρ) + ρ,     α' = 1 − c_obs^req = α + ρ(1 − 2α).

    Оскільки для α < 0,5 величина c_obs^req менша за 1 − α, корекція *дефлює*
    вимогу до покриття: наївна процедура в цьому (дисперсивному) режимі шуму є
    надміру консервативною [32], і коригування відновлює номінальне покриття,
    водночас зменшуючи розмір передбачувальних множин. Для спрямованого шуму
    вираз використовується як наближення першого порядку з ρ, усередненим за
    частками класів.
    """
    rho = flip_probability(M, pos_rate)
    return float(np.clip(alpha + rho * (1.0 - 2.0 * alpha), 1e-4, 0.5))


def true_label_posterior(M: np.ndarray, pos_rate_obs: float) -> np.ndarray:
    """P(істинна = j | спостережувана = o) за матрицею шуму (формула Байєса).

    Апріорні частки *істинних* класів відновлюються з розподілу спостережуваних:
    π_obs = π_true · M, тобто π_true = π_obs · M⁻¹ з обрізанням у симплекс.
    """
    pi_obs = np.array([1.0 - pos_rate_obs, pos_rate_obs])
    try:
        pi_true = np.linalg.solve(M.T, pi_obs)
    except np.linalg.LinAlgError:
        pi_true = pi_obs
    pi_true = np.clip(pi_true, 1e-6, None)
    pi_true = pi_true / pi_true.sum()
    joint = M * pi_true[:, None]                 # joint[j, o] = P(true=j, obs=o)
    post = joint / np.clip(joint.sum(axis=0, keepdims=True), 1e-12, None)
    return post                                  # post[j, o] = P(true=j | obs=o)


def corrected_threshold(S_cal: np.ndarray, y_cal_obs: np.ndarray, M: np.ndarray,
                        pos_rate_obs: float, alpha: float) -> tuple[float, float]:
    """Поріг, за якого *оцінене* покриття щодо істинних міток досягає 1 − α.

    Замість коригування номінального рівня (закрита формула inflated_alpha, яка є
    точною лише для одноелементних передбачувальних множин) покриття щодо істинних
    міток оцінюється безпосередньо: для кандидата q передбачувальна множина
    C_q(x_i) = {k : s(x_i, k) <= q}, а внесок прикладу у покриття дорівнює
    Σ_{k ∈ C_q} P(істинна = k | спостережувана = y_obs,i), обчисленій за матрицею
    шуму. Обирається найменший q із оціненим покриттям не нижче 1 − α, що дає
    найкоротші передбачувальні множини за дотримання цільового покриття.
    Такий варіант коректно враховує й двоелементні множини, які покривають
    істинну мітку незалежно від шуму.
    """
    post = true_label_posterior(M, pos_rate_obs)
    w = post[:, y_cal_obs].T                     # (n, 2): P(true=k | obs_i)
    cands = np.unique(np.concatenate([S_cal.ravel(), [0.0, 1.0]]))
    for q in cands:
        inset = S_cal <= q
        if float((inset * w).sum(axis=1).mean()) >= 1.0 - alpha:
            return float(q), float((inset * w).sum(axis=1).mean())
    return float('inf'), 1.0


def conservative_bound(alpha: float, eps_lo: float, eps_hi: float, kind: str = 'SYM',
                       pos_rate: float = 0.5, kappa: float = 1.0,
                       S_cal: np.ndarray | None = None,
                       y_cal_obs: np.ndarray | None = None) -> float:
    """Межа довірчого інтервалу [eps_lo, eps_hi], що дає консервативнішу процедуру.

    Консервативність означає гарантію не недопокриття щодо істинних міток, тобто
    більший поріг і довші передбачувальні множини. Напрямок залежності порога від
    підставленого рівня шуму не є апріорно очевидним: він визначається тим, як
    перерозподіляються байєсівські ваги P(істинна | спостережувана) зі зростанням
    цього рівня. Тому межа обирається емпірично — на калібрувальній вибірці
    обчислюються пороги для обох меж інтервалу і повертається та, що дає більший
    поріг. Це коректніше за апріорне припущення, що консервативною завжди є
    верхня межа eps_hi.
    """
    if S_cal is None or y_cal_obs is None:
        return max(eps_hi, 0.0)
    best_e, best_q = max(eps_lo, 0.0), -np.inf
    for e in (max(eps_lo, 0.0), max(eps_hi, 0.0)):
        M = noise_matrix(e, kind, pos_rate, kappa)
        q, _ = corrected_threshold(S_cal, y_cal_obs, M, pos_rate, alpha)
        if q > best_q:
            best_q, best_e = q, e
    return best_e


def noise_corrected_conformal(p1_cal: np.ndarray, y_cal_obs: np.ndarray, p1_test: np.ndarray,
                              y_test_true: np.ndarray, y_test_obs: np.ndarray,
                              eps: float, alpha: float = 0.1, kind: str = 'SYM',
                              kappa: float = 1.0, name: str = 'corrected') -> CPResult:
    """Корекція з підстановкою оцінки рівня шуму ε̂ (варіант 3 у п. 2.3.7)."""
    pos_rate = float(np.mean(y_cal_obs))
    M = noise_matrix(eps, kind, pos_rate, kappa)
    Sc = softmax_scores(p1_cal)
    q, _ = corrected_threshold(Sc, y_cal_obs, M, pos_rate, alpha)
    St = softmax_scores(p1_test)
    cov_t, cov_o, size, empty, single = _evaluate_sets(St, q, y_test_true, y_test_obs)
    return CPResult(name, alpha, q, cov_t, cov_o, size, empty, single)


def noise_aware_threshold(scores_obs: np.ndarray, y_obs: np.ndarray, eps: float,
                          alpha: float, pos_rate: float, kind: str = 'SYM',
                          kappa: float = 1.0, grid: int = 400) -> float:
    """Шумостійкий поріг через зв'язок Fn і Fc (підхід [34]).

    Для бінарної задачі спостережувана функція розподілу показників є змішаною:
      Fn(t) = (1 − ρ) Fc(t) + ρ Fw(t),
    де Fc — розподіл показників для правильних міток, Fw — для перевернутих.
    Для показника s(x,y) = 1 − P̂(y|x) перевернута мітка дає s_w = 1 − s_c, тому
    Fw(t) = 1 − Fc(1 − t)⁻, що дає розв'язне рівняння; розв'язок знаходиться
    чисельно на сітці порогів.
    """
    s = np.sort(np.asarray(scores_obs, dtype=float))
    M = noise_matrix(eps, kind, pos_rate, kappa)
    pi = np.array([1.0 - pos_rate, pos_rate])
    rho = float((pi * (1.0 - np.diag(M))).sum())
    if rho <= 1e-6:
        return conformal_threshold(s, alpha)

    ts = np.linspace(0.0, 1.0, grid)
    Fn = np.searchsorted(s, ts, side='right') / len(s)
    # Fc(t) = [Fn(t) − ρ(1 − Fc(1−t))] / (1 − ρ) — рівняння містить Fc з обох боків,
    # тому розв'язується ітераціями з початковим наближенням Fc = Fn.
    Fc = Fn.copy()
    for _ in range(50):
        Fc_mirror = np.interp(1.0 - ts, ts, Fc)
        Fc_new = (Fn - rho * (1.0 - Fc_mirror)) / (1.0 - rho)
        Fc_new = np.clip(np.maximum.accumulate(Fc_new), 0.0, 1.0)
        if np.max(np.abs(Fc_new - Fc)) < 1e-8:
            Fc = Fc_new
            break
        Fc = Fc_new
    idx = np.searchsorted(Fc, 1.0 - alpha, side='left')
    return float(ts[min(idx, len(ts) - 1)])


def noise_aware_conformal(p1_cal: np.ndarray, y_cal_obs: np.ndarray, p1_test: np.ndarray,
                          y_test_true: np.ndarray, y_test_obs: np.ndarray, eps: float,
                          alpha: float = 0.1, kind: str = 'SYM', kappa: float = 1.0,
                          name: str = 'noise_aware') -> CPResult:
    pos_rate = float(np.mean(y_cal_obs))
    Sc = softmax_scores(p1_cal)
    q = noise_aware_threshold(Sc[np.arange(len(y_cal_obs)), y_cal_obs], y_cal_obs, eps,
                              alpha, pos_rate, kind, kappa)
    St = softmax_scores(p1_test)
    cov_t, cov_o, size, empty, single = _evaluate_sets(St, q, y_test_true, y_test_obs)
    return CPResult(name, alpha, q, cov_t, cov_o, size, empty, single)


def oracle_conformal(p1_cal: np.ndarray, y_cal_true: np.ndarray, p1_test: np.ndarray,
                     y_test_true: np.ndarray, y_test_obs: np.ndarray,
                     alpha: float = 0.1) -> CPResult:
    """Оракул: калібрування за істинними мітками (верхня межа якості, варіант 1)."""
    Sc = softmax_scores(p1_cal)
    q = conformal_threshold(Sc[np.arange(len(y_cal_true)), y_cal_true], alpha)
    St = softmax_scores(p1_test)
    cov_t, cov_o, size, empty, single = _evaluate_sets(St, q, y_test_true, y_test_obs)
    return CPResult('oracle', alpha, q, cov_t, cov_o, size, empty, single)
