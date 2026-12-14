"""Два шляхи приймання набору мусять давати той самий результат.

Приймання доступне двома способами: одним викликом
`ingestion.validate_and_prepare` (так працюють CLI і наявний HTTP-обробник) і
конвеєром `pipelines.ingest` (так працює новий веб-застосунок, бо йому потрібні
події про кожен етап). Обидва складаються з тих самих функцій `ingestion.stages`,
і цей тест стежить, щоб вони не розійшлися: інакше користувач, який завантажив
той самий файл двома шляхами, отримав би різні набори — і різні оцінки ε̂.
"""
from __future__ import annotations

import io

import pandas as pd
import pytest

from hepatox_noise.core import Paths
from hepatox_noise.core.events import EventBus
from hepatox_noise.ingestion.validate import validate_and_prepare
from hepatox_noise.pipelines import build
from hepatox_noise.pipelines.base import Context

# Структури будуються так, щоб усі були **різними після канонізації**: інакше
# дедуплікація з'їла б вибірку й тест міряв би не те, що треба. Вуглеводневий
# ланцюжок різної довжини + різна функційна група дають гарантовано унікальні
# канонічні SMILES.
GROUPS = ('O', 'N', 'S', 'Cl', 'Br', 'F', 'C#N', 'C(=O)O', 'C(=O)N', 'OC',
          'NC', 'SC', 'C=O', 'C(O)O', 'C(N)=O')
CHAIN_LENGTHS = range(2, 14)


def _smiles(i: int) -> str:
    return 'C' * CHAIN_LENGTHS[i % len(CHAIN_LENGTHS)] + GROUPS[i // len(CHAIN_LENGTHS)]


def _frame(n: int = 180) -> pd.DataFrame:
    return pd.DataFrame([
        {'Compound Name': f'речовина {i}', 'SMILES': _smiles(i),
         'DILI': 'Most-DILI-Concern' if i % 3 else 'No-DILI-Concern'}
        for i in range(n)])


@pytest.fixture(scope='module')
def content() -> bytes:
    buf = io.StringIO()
    _frame().to_csv(buf, index=False)
    return buf.getvalue().encode('utf-8')


def _via_pipeline(cfg, content, tmp_path):
    ctx = Context(cfg=cfg, paths=Paths.from_cfg(cfg), bus=EventBus('t'),
                  run_id='t', run_dir=tmp_path,
                  params={'content': content, 'filename': 'набір.csv',
                          'name': 'перевірка'})
    build('ingest').run(ctx, only=['read', 'detect', 'labels', 'standardize',
                                   'deduplicate', 'composition', 'folds'])
    return ctx


def test_tables_are_identical(cfg, content, tmp_path):
    direct, rep = validate_and_prepare(content, 'набір.csv', cfg)
    assert rep.ok, rep.errors
    ctx = _via_pipeline(cfg, content, tmp_path)
    pd.testing.assert_frame_equal(direct, ctx['table'])


def test_detected_columns_agree(cfg, content, tmp_path):
    _, rep = validate_and_prepare(content, 'набір.csv', cfg)
    ctx = _via_pipeline(cfg, content, tmp_path)
    assert ctx['columns'] == {'smiles': rep.detected['smiles_column'],
                              'label': rep.detected['label_column'],
                              'id': rep.detected['id_column']}


def test_statistics_agree(cfg, content, tmp_path):
    _, rep = validate_and_prepare(content, 'набір.csv', cfg)
    ctx = _via_pipeline(cfg, content, tmp_path)
    assert ctx.state['report']['stats'] == rep.stats


def test_warnings_agree(cfg, content, tmp_path):
    _, rep = validate_and_prepare(content, 'набір.csv', cfg)
    ctx = _via_pipeline(cfg, content, tmp_path)
    assert ctx.state['report']['warnings'] == rep.warnings


def test_rejection_reason_agrees(cfg, tmp_path):
    """Відмова мусить бути однаковою і за фактом, і за формулюванням."""
    tiny = io.StringIO()
    _frame(20).to_csv(tiny, index=False)
    data = tiny.getvalue().encode('utf-8')

    from hepatox_noise.pipelines.base import PipelineError

    out, rep = validate_and_prepare(data, 'малий.csv', cfg)
    assert out is None and not rep.ok

    with pytest.raises(PipelineError) as e:
        _via_pipeline(cfg, data, tmp_path)
    assert any(err.split('—')[0].strip() in str(e.value) for err in rep.errors), \
        f'конвеєр відмовив інакше: {e.value} проти {rep.errors}'


def test_stage_order_matches_pipeline_steps():
    """Опис етапів для інтерфейсу мусить збігатися з кроками конвеєра."""
    from hepatox_noise.ingestion.stages import STAGE_ORDER

    ids = [s.id for s in build('ingest').steps]
    assert [sid for sid, _, _ in STAGE_ORDER] == ids[:len(STAGE_ORDER)]
