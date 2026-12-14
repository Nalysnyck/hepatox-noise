"""Стан навченої моделі: на чому її навчено, скидання та історія.

Навчена метамодель — не просто файл на диску. Вона прив'язана до конкретної
навчальної вибірки, і діагностувати нею набір, який входив у цю саму вибірку,
означає міряти лінійку самою собою. Тому модуль тримає поряд із моделлю запис
про те, на чому її навчено, і не дає цьому запису розійтися з файлом: обидва
пишуться й архівуються разом.

Скидання не видаляє модель, а переносить її в історію. Навчання коштує годин,
і втратити попередню модель через натискання однієї кнопки не можна.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

#: Файли, що разом становлять навчену модель. Архівуються й повертаються
#: тільки всі разом: метамодель без `meta_model.json` не завантажується, а без
#: моделі рівня прикладу немає балів підозрілості.
MODEL_FILES = ('meta_model.joblib', 'meta_model.json', 'instance_model.joblib')

#: Запис про навчальну вибірку. Лежить поряд із моделлю, а не в каталозі
#: прогону: прогін можна видалити, а прив'язка має пережити це.
PIN_FILE = 'trained_on.json'

HISTORY_DIR = 'history'


def _pin_path(models_dir: Path) -> Path:
    return models_dir / PIN_FILE


def read_pin(models_dir: Path) -> dict[str, Any] | None:
    """Запис про навчальну вибірку, якщо він є."""
    p = _pin_path(models_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        # Пошкоджений запис не має робити модель недоступною: краще показати
        # модель без прив'язки, ніж не показати нічого.
        return None


def write_pin(models_dir: Path, *, datasets: list[str], source: str,
              run_id: str = '', arch: str = '', n_meta_examples: int = 0,
              scheme: str = '', metrics: dict[str, Any] | None = None) -> dict:
    """Прив'язує навчену модель до вибірки, на якій її навчено."""
    pin = {
        'trained_at': datetime.now().isoformat(timespec='seconds'),
        'datasets': sorted(datasets),
        'source': source,                  # reference | uploaded
        'run_id': run_id,
        'arch': arch,
        'n_meta_examples': int(n_meta_examples),
        'scheme': scheme,
        'metrics': metrics or {},
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    _pin_path(models_dir).write_text(
        json.dumps(pin, ensure_ascii=False, indent=2), encoding='utf-8')
    return pin


def is_trained(models_dir: Path) -> bool:
    """Чи придатна модель до використання.

    Перевіряються обидва обов'язкові файли, а не лише метамодель: без
    `meta_model.json` невідомо, які ознаки й у якому порядку вона чекає.
    """
    return ((models_dir / 'meta_model.joblib').exists()
            and (models_dir / 'meta_model.json').exists())


def state(models_dir: Path) -> dict[str, Any]:
    """Повний стан навченості для застосунку."""
    trained = is_trained(models_dir)
    pin = read_pin(models_dir) if trained else None
    meta: dict[str, Any] = {}
    jp = models_dir / 'meta_model.json'
    if trained and jp.exists():
        try:
            raw = json.loads(jp.read_text(encoding='utf-8'))
            meta = {'arch': raw.get('arch'),
                    'n_features': raw.get('n_features'),
                    'n_meta_examples': raw.get('n_meta_examples'),
                    'classes': raw.get('classes', [])}
        except (json.JSONDecodeError, OSError):
            meta = {}
    return {
        'trained': trained,
        'instance_model': (models_dir / 'instance_model.joblib').exists(),
        'pinned': pin,
        'model': meta,
        'n_history': len(history(models_dir)),
    }


def history(models_dir: Path) -> list[dict[str, Any]]:
    """Архівовані моделі, найновіші першими."""
    root = models_dir / HISTORY_DIR
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(root.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        entry: dict[str, Any] = {'id': d.name, 'archived_at': d.name,
                                 'files': sorted(f.name for f in d.iterdir()
                                                 if f.is_file())}
        pin = read_pin(d)
        if pin:
            entry['pinned'] = pin
        jp = d / 'meta_model.json'
        if jp.exists():
            try:
                raw = json.loads(jp.read_text(encoding='utf-8'))
                entry['arch'] = raw.get('arch')
                entry['n_features'] = raw.get('n_features')
                entry['n_meta_examples'] = raw.get('n_meta_examples')
            except (json.JSONDecodeError, OSError):
                pass
        entry['size_bytes'] = sum(f.stat().st_size for f in d.iterdir()
                                  if f.is_file())
        out.append(entry)
    return out


def reset(models_dir: Path) -> dict[str, Any]:
    """Переносить поточну модель в історію й знімає прив'язку.

    Повертає опис архіву. Якщо моделі немає, нічого не робить і повідомляє
    про це: повторне натискання кнопки не має бути помилкою.
    """
    if not is_trained(models_dir):
        return {'archived': False, 'reason': 'немає навченої моделі'}

    # Підпис із точністю до секунди не унікальний: скидання й повернення з
    # історії відбуваються одне за одним, у ту саму секунду, і без суфікса
    # друга операція перезаписала б архів, з якого щойно читала.
    root = models_dir / HISTORY_DIR
    base = datetime.now().strftime('%Y%m%d-%H%M%S')
    stamp, n = base, 1
    while (root / stamp).exists():
        n += 1
        stamp = f'{base}-{n}'
    dest = root / stamp
    dest.mkdir(parents=True, exist_ok=True)

    moved: list[str] = []
    for name in (*MODEL_FILES, PIN_FILE):
        src = models_dir / name
        if src.exists():
            shutil.move(str(src), str(dest / name))
            moved.append(name)

    return {'archived': True, 'id': stamp, 'files': moved,
            'path': str(dest)}


def restore(models_dir: Path, archive_id: str) -> dict[str, Any]:
    """Повертає модель з історії, попередньо заархівувавши поточну."""
    src = models_dir / HISTORY_DIR / archive_id
    if not src.is_dir():
        raise FileNotFoundError(f'history holds no entry "{archive_id}"')

    previous = reset(models_dir)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, models_dir / f.name)
    return {'restored': archive_id, 'previous': previous}
