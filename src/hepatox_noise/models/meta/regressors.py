"""Чотири архітектури метамоделі-оркестратора (п. 2.2.2) + класифікатор типу шуму.

1) LightGBM із квантильною регресією — базовий варіант (три окремі моделі);
2) квантильні регресійні ліси — непараметрична оцінка повного умовного розподілу;
3) багатошаровий перцептрон із пінбольними виходами;
4) конформалізована квантильна регресія (CQR) [23] — гарантія покриття за скінченної вибірки.

Усі варіанти реалізують спільний інтерфейс fit/predict, де predict повертає
трійку (нижня межа, точкова оцінка, верхня межа) з післяобробкою сортуванням (п. 2.3.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Рівень шуму розмітки за визначенням лежить у [0; 0.5]: за ε > 0.5 мітки були б
# неправильними частіше, ніж правильними, що для двох класів еквівалентно
# суцільному перевертанню з рівнем 1 − ε. Верхня межа сітки породження — 0.48.
EPS_MIN, EPS_MAX = 0.0, 0.5


def sort_triple(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, ...]:
    """Післяобробка: обмеження області значень і сортування lo <= mid <= hi (п. 2.3.3).

    Крім сортування, трійка обмежується відрізком [0; 0.5]. Без цього регресія
    екстраполює за межі області визначення величини: на мета-вибірці
    спостерігалися точкові оцінки до 1.04, тобто «104 % хибних міток». Такі
    значення не лише беззмістовні, а й псують метрики — одна точка з похибкою
    0.6 важить у MAE стільки ж, скільки десяток звичайних.

    Обмеження виконується **після** сортування, щоб не порушити порядок меж.
    """
    T = np.sort(np.column_stack([lo, mid, hi]), axis=1)
    T = np.clip(T, EPS_MIN, EPS_MAX)
    return T[:, 0], T[:, 1], T[:, 2]


def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Пінбольна (квантильна) функція втрат (2.2)."""
    u = np.asarray(y) - np.asarray(q)
    return float(np.mean(u * (alpha - (u < 0).astype(float))))


class MetaRegressor:
    name = 'base'

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MetaRegressor':
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError


# --------------------------------------------------------- 1) LightGBM quantile

class LGBMQuantile(MetaRegressor):
    name = 'lgbm_quantile'

    def __init__(self, cfg, alpha_lo=0.05, alpha_hi=0.95, seed: int = 0):
        self.c = dict(cfg.meta['lgbm'])
        self.alpha_lo, self.alpha_hi, self.seed = alpha_lo, alpha_hi, seed
        self.models: dict[str, object] = {}

    def _make(self, objective: str, alpha: float | None = None):
        import lightgbm as lgb

        kw = dict(n_estimators=int(self.c['n_estimators']),
                  learning_rate=float(self.c['learning_rate']),
                  num_leaves=int(self.c['num_leaves']),
                  min_child_samples=int(self.c['min_child_samples']),
                  subsample=float(self.c['subsample']), subsample_freq=1,
                  colsample_bytree=float(self.c['colsample_bytree']),
                  reg_lambda=float(self.c['reg_lambda']),
                  random_state=self.seed, n_jobs=1, verbose=-1)
        if objective == 'quantile':
            return lgb.LGBMRegressor(objective='quantile', alpha=alpha, **kw)
        return lgb.LGBMRegressor(objective='mae', **kw)   # MAE для точкової оцінки (п. 2.1.7)

    def fit(self, X, y):
        self.models['mid'] = self._make('mae').fit(X, y)
        self.models['lo'] = self._make('quantile', self.alpha_lo).fit(X, y)
        self.models['hi'] = self._make('quantile', self.alpha_hi).fit(X, y)
        return self

    def predict(self, X):
        return sort_triple(self.models['lo'].predict(X), self.models['mid'].predict(X),
                           self.models['hi'].predict(X))


# ---------------------------------------------------- 2) Quantile Regression Forest

class QuantileForest(MetaRegressor):
    name = 'qrf'

    def __init__(self, cfg, alpha_lo=0.05, alpha_hi=0.95, seed: int = 0):
        self.c = dict(cfg.meta['qrf'])
        self.alpha_lo, self.alpha_hi, self.seed = alpha_lo, alpha_hi, seed
        self.model = None

    def fit(self, X, y):
        from quantile_forest import RandomForestQuantileRegressor

        self.model = RandomForestQuantileRegressor(
            n_estimators=int(self.c['n_estimators']),
            min_samples_leaf=int(self.c['min_samples_leaf']),
            random_state=self.seed, n_jobs=1).fit(X, y)
        return self

    def predict(self, X):
        q = self.model.predict(X, quantiles=[self.alpha_lo, 0.5, self.alpha_hi])
        return sort_triple(q[:, 0], q[:, 1], q[:, 2])


# --------------------------------------------------- 3) MLP з пінбольними виходами

class PinballMLP(MetaRegressor):
    name = 'mlp_pinball'

    def __init__(self, cfg, alpha_lo=0.05, alpha_hi=0.95, seed: int = 0):
        self.c = dict(cfg.meta['mlp'])
        self.alphas = (alpha_lo, 0.5, alpha_hi)
        self.seed = seed
        self.net = None
        self.mu = self.sd = None

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        layers: list[nn.Module] = []
        d = X.shape[1]
        for h in self.c['hidden']:
            layers += [nn.Linear(d, int(h)), nn.ReLU()]
            d = int(h)
        layers += [nn.Linear(d, 3)]
        self.net = nn.Sequential(*layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=float(self.c['lr']),
                               weight_decay=float(self.c['weight_decay']))
        a = torch.tensor(self.alphas, dtype=torch.float32)
        for _ in range(int(self.c['epochs'])):
            opt.zero_grad()
            q = self.net(Xt)                           # (N, 3)
            u = yt.unsqueeze(1) - q
            loss = (u * (a - (u < 0).float())).mean()  # суміш пінбольних втрат (2.2)
            loss.backward()
            opt.step()
        return self

    def predict(self, X):
        import torch

        with torch.no_grad():
            q = self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)).numpy()
        return sort_triple(q[:, 0], q[:, 1], q[:, 2])


# ------------------------------------------- 4) Конформалізована квантильна регресія

class ConformalizedQuantile(MetaRegressor):
    """CQR [23]: квантильна регресія + конформне калібрування залишків.

    Навчальна мета-вибірка розбивається на власне навчальну та калібрувальну частини
    (розбиття за базовим набором, щоб не порушити залежність мета-прикладів).
    Поправка E = Quantile_{1-α}( max(q̂_lo − y, y − q̂_hi) ) розширює інтервал до
    гарантованого покриття за скінченної вибірки.
    """

    name = 'cqr'

    def __init__(self, cfg, alpha_lo=0.05, alpha_hi=0.95, seed: int = 0):
        self.base = LGBMQuantile(cfg, alpha_lo, alpha_hi, seed)
        self.alpha = alpha_lo + (1.0 - alpha_hi)      # номінальна похибка
        self.cal_fraction = float(cfg.meta['cqr']['cal_fraction'])
        self.seed = seed
        self.E = 0.0

    def fit(self, X, y, groups: np.ndarray | None = None):
        rng = np.random.default_rng(self.seed)
        n = len(y)
        if groups is not None:
            uniq = np.unique(groups)
            rng.shuffle(uniq)
            n_cal_groups = max(1, int(round(self.cal_fraction * len(uniq))))
            cal_groups = set(uniq[:n_cal_groups].tolist())
            cal = np.array([g in cal_groups for g in groups])
        else:
            cal = np.zeros(n, dtype=bool)
            cal[rng.choice(n, size=max(1, int(self.cal_fraction * n)), replace=False)] = True
        self.base.fit(X[~cal], y[~cal])
        lo, _, hi = self.base.predict(X[cal])
        scores = np.maximum(lo - y[cal], y[cal] - hi)
        k = int(np.ceil((cal.sum() + 1) * (1 - self.alpha)))
        k = min(max(k, 1), len(scores))
        self.E = float(np.sort(scores)[k - 1])
        return self

    def predict(self, X):
        lo, mid, hi = self.base.predict(X)
        return sort_triple(lo - self.E, mid, hi + self.E)


class CrossConformalForest(MetaRegressor):
    """Квантильний ліс із перехресним конформним калібруванням **ширини**.

    Навіщо. Квантильний ліс дає найкращу точкову оцінку з усіх архітектур, але
    його інтервали систематично заширокі: виміряне покриття 0,943 проти
    номінальних 0,90. Заширокий інтервал не є безпечним боком помилки — він
    просто менш інформативний, а заявлена довірча ймовірність перестає
    відповідати дійсній.

    Два рішення, кожне з яких виникло з невдалої спроби.

    *Калібрування «одна група осторонь», а не k частин.* Перша версія ділила
    навчальні групи на чотири частини, тож калібрувальні моделі бачили ~6 груп,
    тоді як підсумкова — 8. Поправка вийшла нульовою: моделі, навчені на меншій
    вибірці, мають інакшу ширину інтервалу, і калібрування міряло не ту
    величину. Тепер кожна група відкладається окремо, і калібрувальна модель
    бачить рівно стільки ж груп, скільки підсумкова, мінус одна.

    *Поправка мультиплікативна, а не адитивна.* Покриття різко неоднорідне між
    наборами (від 0,66 до 1,00), і стала добавка до меж зсунула б усі набори
    однаково, зіпсувавши ті, де покриття вже замале. Оцінка невідповідності
    нормується на ширину інтервалу, тому поправка діє пропорційно: там, де
    модель і так непевна й інтервал широкий, корекція більша в абсолютних
    одиницях.

    *Оцінка рахується від центра інтервалу, а не від його меж.* Класична
    оцінка CQR `max(lo − y, y − hi)` тут непридатна, і причина в самій задачі:
    рівень шуму набуває лише дванадцяти номінальних значень, а квантилі лісу —
    це значення самої вибірки. Тому **маса оцінок припадає точно на нуль**:
    істинне значення раз у раз лежить рівно на межі інтервалу. Виміряно: на
    607 калібрувальних прикладах 90-й квантиль дорівнював рівно 0,0, тобто
    поправка виходила порожньою; а коли не виходила, покриття змінювалося за
    рахунок перекидання прикладів, що лежать точно на межі, майже без зміни
    ширини. Формально допуск виконувався, фактично калібрування трималося на
    збігах.

    Нормований залишок `|y − mid| / (hi − lo)` цієї вади не має: збіги
    припадають на нуль, тобто на **нижній** кінець розподілу оцінок, і на
    90-й квантиль не впливають. Ціною є симетричність підсумкового інтервалу
    відносно точкової оцінки; асиметрію лісу це втрачає, зате ширина
    лишається локально адаптивною — вона пропорційна тій, яку передбачив ліс.
    """

    name = 'cqrf'

    def __init__(self, cfg, alpha_lo=0.05, alpha_hi=0.95, seed: int = 0):
        self.cfg = cfg
        self.alpha_lo, self.alpha_hi, self.seed = alpha_lo, alpha_hi, seed
        self.alpha = alpha_lo + (1.0 - alpha_hi)
        self.base = QuantileForest(cfg, alpha_lo, alpha_hi, seed)
        self.E = 0.0

    @staticmethod
    def _scores(lo, y, hi, mid=None):
        """Нормований залишок від центра інтервалу.

        `mid` типово — середина відрізка; у навчанні передається точкова оцінка
        моделі.
        """
        w = np.maximum(hi - lo, 1e-9)
        c = (lo + hi) / 2.0 if mid is None else mid
        return np.abs(y - c) / w

    def fit(self, X, y, groups: np.ndarray | None = None):
        scores: list[np.ndarray] = []
        if groups is not None:
            for gval in np.unique(groups):
                held = groups == gval
                if held.all() or not held.any():
                    continue
                b = QuantileForest(self.cfg, self.alpha_lo, self.alpha_hi, self.seed)
                b.fit(X[~held], y[~held])
                lo, mid, hi = b.predict(X[held])
                scores.append(self._scores(lo, y[held], hi, mid))
        if scores:
            s = np.concatenate(scores)
            k = int(np.ceil((len(s) + 1) * (1 - self.alpha)))
            k = min(max(k, 1), len(s))
            self.E = float(np.sort(s)[k - 1])
        else:
            self.E = 0.0
        self.base.fit(X, y)
        return self

    def predict(self, X):
        lo, mid, hi = self.base.predict(X)
        w = np.maximum(hi - lo, 1e-9)
        return sort_triple(mid - self.E * w, mid, mid + self.E * w)


META_REGRESSORS = {
    'lgbm_quantile': LGBMQuantile,
    'qrf': QuantileForest,
    'mlp_pinball': PinballMLP,
    'cqr': ConformalizedQuantile,
    'cqrf': CrossConformalForest,
}
