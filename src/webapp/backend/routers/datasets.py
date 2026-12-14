"""Завантаження набору: вимоги, перевірка без збереження, приймання.

Перевірка і приймання — два різних маршрути свідомо. Користувач має побачити,
що саме станеться з його файлом (скільки рядків вилучиться й чому), **до**
того, як набір з'явиться в системі: обчислення представлень триває хвилини, і
запускати їх для файлу, який не проходить вимог, немає сенсу.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from hepatox_noise.core import Paths, load_config
from hepatox_noise.ingestion import stages as sg
from hepatox_noise.ingestion.validate import schema as contract_schema
from hepatox_noise.ingestion.validate import validate_and_prepare
from hepatox_noise.data import training_overlap
from hepatox_noise.models import registry
from hepatox_noise.pipelines.runner import safe_name

from ..jobs import MANAGER
from ..schemas import DatasetOut, RunOut, ValidationOut

router = APIRouter(tags=['набори даних'])

#: Більше за це читати в пам'ять немає підстав: межа обсягу — 6000 рядків.
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


def _paths() -> Paths:
    return Paths.from_cfg(load_config(None))


@router.get('/dataset-contract', summary='Вимоги до завантажуваного набору')
def dataset_contract() -> dict:
    """Машиночитний опис вимог — із нього вкладка малює правила завантаження."""
    s = contract_schema()
    s['stages'] = [{'id': i, 'title': t, 'description': d}
                   for i, t, d in sg.STAGE_ORDER]
    s['limits'] = {'min_rows': sg.MIN_ROWS, 'max_rows': sg.MAX_ROWS,
                   'recommended_rows': list(sg.RECOMMENDED_RANGE),
                   'max_file_bytes': MAX_UPLOAD_BYTES}
    return s


async def _read_upload(file: UploadFile) -> bytes:
    content = await file.read()
    if not content:
        raise HTTPException(400, 'the file is empty')
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f'the file is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB')
    return content


@router.post('/datasets/validate', response_model=ValidationOut,
             summary='Перевірити файл, нічого не зберігаючи')
async def validate(file: UploadFile = File(...),
                   smiles_col: str | None = Form(None),
                   label_col: str | None = Form(None),
                   id_col: str | None = Form(None)) -> dict:
    content = await _read_upload(file)
    cfg = load_config(None)
    _, rep = validate_and_prepare(content, file.filename or '', cfg,
                                  smiles_col=smiles_col, label_col=label_col,
                                  id_col=id_col)
    return rep.to_dict()


@router.post('/datasets', response_model=RunOut, status_code=202,
             summary='Прийняти набір: запускає конвеєр приймання')
async def upload(file: UploadFile = File(...), name: str = Form(...),
                 role: str = Form('test'),
                 smiles_col: str | None = Form(None),
                 label_col: str | None = Form(None),
                 id_col: str | None = Form(None)) -> dict:
    """Повертає прогін: обчислення представлень триває хвилини.

    Назва набору стає частиною шляху на диску, тому проходить через
    `safe_name`: вона приходить від користувача.
    """
    content = await _read_upload(file)
    clean = safe_name(name)
    if (_paths().datasets / f'{clean}.parquet').exists():
        raise HTTPException(409, f'a dataset named "{clean}" already exists — choose another name')
    try:
        job = MANAGER.start('ingest', load_config(None), {
            'content': content, 'filename': file.filename or '', 'name': clean,
            'role': role if role in ('train', 'test') else 'test',
            'smiles_col': smiles_col, 'label_col': label_col, 'id_col': id_col})
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return job.snapshot()


@router.get('/datasets', response_model=list[DatasetOut],
            summary='Набори, доступні для діагностики')
def datasets() -> list[dict]:
    """Прийняті набори (шар 08) і еталонні набори проєкту (шар 03)."""
    import pandas as pd

    cfg = load_config(None)
    paths = Paths.from_cfg(cfg)
    out: list[dict] = []

    pinned = set((registry.read_pin(paths.models) or {}).get('datasets') or [])

    for p in sorted(paths.datasets.glob('*.parquet')):
        rec: dict = {'name': p.stem, 'source': 'uploaded', 'path': str(p),
                     'n': 0, 'pos_rate': None, 'warnings': [], 'role': 'test',
                     'train_overlap': None,
                     'pinned': p.stem in pinned}
        try:
            t = pd.read_parquet(p, columns=['label'])
            rec['n'] = int(len(t))
            rec['pos_rate'] = round(float(t['label'].mean()), 4)
        except Exception:
            rec['warnings'] = ['не вдалося прочитати таблицю']
        # Паспорт лежить поряд із таблицею; каталог прогону — лише запасний
        # шлях для наборів, прийнятих до появи паспорта-сусіда.
        side = p.with_suffix('.json')
        d = _read_json(side)
        if d is None:
            d = next((j for j in (_read_json(rd) for rd in
                                  sorted(paths.runs.glob('*/dataset.json'),
                                         reverse=True))
                      if j and j.get('name') == p.stem), None)
        if d:
            rec['run_id'] = d.get('run_id')
            rec['warnings'] = d.get('warnings', [])
            rec['role'] = d.get('role', 'test')
            rec['source_file'] = d.get('source_file', '')
        out.append(rec)

    # Еталонні набори мають роль за призначенням, а не за вибором: ті, з яких
    # породжено мета-приклади, — навчальні; решта — клінічні набори з
    # невідомим рівнем шуму, тобто застосування.
    #
    # Порівнюється корінь назви до «__»: у конфігурації перелічено третини
    # («clinical__s1of3»), а в шарі 03_primary лежить джерело цілком
    # («clinical»). Без цього жоден набір не впізнавався б як навчальний.
    base = {d.split('__')[0] for d in cfg['data']['base_datasets']}

    # Частка сполук, присутніх у навчальних джерелах. Назва набору про це не
    # свідчить: клінічний корпус зведено з чотирьох окремих наборів шару
    # 03_primary (ADR-0006), тож «dilirank» не є відкладеним, хоч у переліку
    # базових його немає. Виміряно, а не припущено.
    ov = training_overlap.load(cfg, paths)

    for p in sorted(paths.primary.glob('*.parquet')):
        try:
            t = pd.read_parquet(p, columns=['label'])
            n = int(t['label'].notna().sum())
            pr = round(float(t['label'].dropna().mean()), 4) if n else None
        except Exception:
            n, pr = 0, None
        frac = training_overlap.fraction_for(ov, p.stem)
        out.append({'name': p.stem, 'source': 'reference', 'n': n,
                    'pos_rate': pr, 'path': str(p), 'warnings': [],
                    'role': 'train' if p.stem.split('__')[0] in base else 'test',
                    'train_overlap': frac,
                    'pinned': (p.stem in pinned
                               or p.stem.split('__')[0] in {d.split('__')[0]
                                                            for d in pinned})})
    return out


def _read_json(p) -> dict | None:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


@router.delete('/datasets/{name}', summary='Видалити прийнятий набір')
def delete_dataset(name: str) -> dict:
    """Видаляє лише з шару 08: еталонні набори проєкту недоторкані."""
    paths = _paths()
    clean = safe_name(name)
    p = paths.datasets / f'{clean}.parquet'
    if not p.exists():
        raise HTTPException(404, f'no accepted dataset named "{name}"')
    pinned = (registry.read_pin(paths.models) or {}).get('datasets') or []
    if clean in pinned:
        raise HTTPException(
            409, f'набір «{clean}» прив\'язаний до навченої моделі: спершу '
                 f'скиньте навченість, інакше модель лишиться без запису про '
                 f'те, на чому її навчено')
    p.unlink()
    p.with_suffix('.json').unlink(missing_ok=True)
    return {'deleted': clean}
