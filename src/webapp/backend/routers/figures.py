"""Маршрути рисунків розділу 4: числа з поточних артефактів.

Чому окремий маршрут, а не розширення `/methodology`. Рисунків одинадцять, і
кожен читає свій файл шару `07_reporting`. Віддавати їх разом означало б
читати одинадцять таблиць на кожне відкриття вкладки методики, хоча бачить
користувач один графік. Тут кожен береться окремо і лише тоді, коли потрібен.

Чому дані, а не зображення. Рисунок у записці — знімок стану на момент
написання. Якщо застосунок віддаватиме картинку, вона розійдеться з тим, що
на диску, і помітити це буде нічим. Тому віддаються числа, а малює їх
фронтенд — із тієї самої таблиці, яку показує поряд.

Відсутній файл не є помилкою: частина артефактів постає лише після
дослідницьких прогонів CLI. Для такого рисунка повертається `available: false`
із назвою файлу, якого бракує, і вкладка каже це прямо замість порожньої рамки.

Самі перетворення лежать у `reporting.figure_data`, бо ними користується ще й
збірка записки; тут — лише маршрути.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from hepatox_noise.core import Paths, load_config
from hepatox_noise.reporting.figure_data import FIGURES, available, build

router = APIRouter(tags=['графіки'])


def _paths() -> Paths:
    return Paths.from_cfg(load_config(None))


@router.get('/figures', summary='Перелік рисунків і наявність їхніх даних')
def figures() -> list[dict]:
    paths = _paths()
    return [{'id': fid, 'title': title, 'source': src, 'thesis_figure': num,
             'available': available(paths, fid)}
            for fid, (title, src, num) in FIGURES.items()]


@router.get('/figures/{figure_id}', summary='Дані одного рисунка')
def figure(figure_id: str) -> dict:
    if figure_id not in FIGURES:
        raise HTTPException(404, f'unknown figure "{figure_id}"; available: '
                                 f'{", ".join(sorted(FIGURES))}')
    title, src, num = FIGURES[figure_id]
    head = {'id': figure_id, 'title': title, 'source': src, 'thesis_figure': num}
    try:
        data = build(_paths(), figure_id)
    except FileNotFoundError:
        return {**head, 'available': False,
                'reason': f'{src} is not in layer 07_reporting yet'}
    except (KeyError, ValueError) as e:
        # Артефакт від іншої версії конвеєра: сказати це прямо корисніше, ніж
        # віддати порожній графік, який виглядає як «даних немає».
        return {**head, 'available': False,
                'reason': f'{src} does not have the expected columns: {e}'}
    return {**head, 'available': True, **data}
