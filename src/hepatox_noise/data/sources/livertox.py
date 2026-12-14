"""Зведений перелік LiverTox -> таблиця «діюча речовина, оцінка ймовірності A-E».

LiverTox використовується як додаткове, частково незалежне джерело анотацій
для аналізу міжджерельної узгодженості (п. 2.1.4), а не як базовий набір для
породження мета-прикладів.

Запуск:  .venv/bin/python -m hepatox_noise.data.sources.livertox

Вхід — незмінне вивантаження з `00_external`, вихід — `02_interim/livertox.csv`
(ADR-0001: шар читає з шару нижче і пише у свій).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MASTERLIST = Path('livertox') / 'livertox_NBK547852' / 'masterlist02-26.xlsx'
COLUMNS = ['name', 'likelihood', 'likelihood_letter', 'hd',
           'Primary Classification', 'Secondary Classification', 'In LiverTox']


def parse(xlsx: Path) -> pd.DataFrame:
    """Розбирає зведений перелік LiverTox у таблицю оцінок ймовірності."""
    import openpyxl

    ws = openpyxl.load_workbook(xlsx, read_only=True).active
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame([r[:10] for r in rows[2:]],
                      columns=[str(c).strip() for c in rows[1][:10]])
    df = df[df['Ingredient'].notna()]
    df['name'] = df['Ingredient'].str.strip()
    df['likelihood'] = df['Likelihood Score'].astype(str).str.strip()
    # рядки-повтори заголовка та формули Excel серед даних
    df = df[~df['likelihood'].isin(['Likelihood Score'])
            & ~df['likelihood'].str.startswith('=')]
    df['likelihood_letter'] = df['likelihood'].str.extract(r'([ABCDEX])')[0]
    df['hd'] = df['likelihood'].str.contains('HD')
    return df[COLUMNS]


def main(argv: list[str] | None = None) -> int:
    from ...core import Paths, load_config

    paths = Paths.from_cfg(load_config(argv[0] if argv else None))
    src = paths.external / MASTERLIST
    if not src.exists():
        print(f'немає вивантаження LiverTox: {src}')
        return 1
    df = parse(src)
    out = paths.interim / 'livertox.csv'
    df.to_csv(out, index=False)
    print(f'{len(df)} записів -> {out}')
    print(df['likelihood'].value_counts().to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
