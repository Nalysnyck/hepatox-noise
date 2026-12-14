"""Корінь проєкту та шари даних (ADR-0001).

Єдине місце, де в системі народжуються шляхи. Правило ADR-0001: жоден модуль не
будує шлях із рядка — тільки через поля `Paths`.

Корінь визначається **маркером**, а не глибиною файлу в дереві. До цього було
`Path(__file__).resolve().parents[2]`, тому переміщення модуля на один рівень
змінювало всі шляхи до даних: конвеєр починав писати в неправильні каталоги, не
повідомляючи про це. Маркер такої залежності не має.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_MARKER = 'pyproject.toml'


def project_root(start: Path | None = None) -> Path:
    """Корінь проєкту: найближчий каталог угору, що містить маркер."""
    here = (start or Path(__file__)).resolve()
    for p in (here, *here.parents):
        if (p / ROOT_MARKER).exists():
            return p
    raise RuntimeError(
        f'project root not found: no {ROOT_MARKER} in {here} or above')


ROOT = project_root()

# Шарова конвенція каталогів даних (ADR-0001). Ключ — поле Paths, значення —
# каталог за замовчуванням. Конфігурація може перевизначити будь-який шар.
LAYERS: dict[str, str] = {
    'external': 'data/00_external',        # незмінні вивантаження з мережі
    'raw': 'data/01_raw',                  # сирі табличні набори
    'interim': 'data/02_interim',          # кеші, каталоги, проміжні таблиці
    'primary': 'data/03_primary',          # стандартизовані набори
    'feature': 'data/04_feature',          # представлення сполук
    'model_input': 'data/05_model_input',  # таблиці мета-прикладів
    'models': 'data/06_models',            # серіалізовані моделі
    'reporting': 'data/07_reporting',      # метрики, діагностики, звіти
    'experiments': 'data/experiments',     # артефакти прогонів (ensemble, instances)
    # Шари 08-09 з'явилися разом із веб-застосунком: набори, які завантажив
    # користувач, і прогони, які він запустив. Вони свідомо відокремлені від
    # 00-07: там дані пояснювальної записки, відтворювані з джерел, а тут —
    # дані сеансів роботи, які можна видалити без втрати результатів.
    'datasets': 'data/08_datasets',        # набори, прийняті від користувача
    'runs': 'data/09_runs',                # прогони: події, підсумки, черги
}

# Старі імена шарів -> нові, **лише для ключів конфігурації**: профіль, у якому
# написано `paths: {reports: ...}`, має й далі працювати. Псевдонімів-властивостей
# на самому об'єкті `Paths` немає свідомо: коли той самий каталог доступний під
# двома іменами, у коді заводяться два словники назв для одного поняття, і через
# півроку незрозуміло, чи `paths.meta` і `paths.model_input` — те саме.
ALIASES: dict[str, str] = {
    'processed': 'primary',
    'meta': 'model_input',
    'reports': 'reporting',
    'artifacts': 'experiments',
}


@dataclass(frozen=True)
class Paths:
    """Шари даних конвеєра.

    Шар читає лише з шару нижче і пише лише у свій шар (ADR-0001). Жоден модуль
    не будує шляхи з рядків — тільки через поля цього об'єкта.
    """

    external: Path
    raw: Path
    interim: Path
    primary: Path
    feature: Path
    model_input: Path
    models: Path
    reporting: Path
    experiments: Path
    datasets: Path
    runs: Path

    @staticmethod
    def from_cfg(cfg: Any) -> 'Paths':
        given = dict((cfg.get('paths') if hasattr(cfg, 'get') else None) or {})
        # перенесення старих ключів конфігурації на нові шари
        for old, new in ALIASES.items():
            if old in given and new not in given:
                given[new] = given.pop(old)
        d = {k: ROOT / given.get(k, v) for k, v in LAYERS.items()}
        for v in d.values():
            v.mkdir(parents=True, exist_ok=True)
        return Paths(**d)

    def describe(self) -> dict[str, str]:
        """Обчислені шляхи для перевірки перед прогоном (`hepatox paths`)."""
        return {k: str(getattr(self, k)) for k in LAYERS}
