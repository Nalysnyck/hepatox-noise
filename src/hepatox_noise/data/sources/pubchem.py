"""Назви препаратів -> канонічні SMILES із PubChem PUG REST (п. 2.4.3).

Джерела назв: DILIrank, DILIrank 2.0, DILIst, LiverTox. Відповіді кешуються
у `02_interim/pubchem_cache.json`, тому повторні прогони не залежать від
мережі й відтворюються навіть після оновлення записів у базі.

Запуск:  .venv/bin/python -m hepatox_noise.data.sources.pubchem
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CACHE_NAME = 'pubchem_cache.json'
# набір -> стовпець із назвою сполуки (назви стовпців у джерелах різні)
NAME_COLUMNS = {'dilirank': 'Compound Name',
                'dilirank2': 'CompoundName',
                'dilist': 'CompoundName'}
RATE_DELAY = 0.25          # <= 5 запитів/с за умовами PUG REST
MAX_ATTEMPTS = 4


def cache_path(paths) -> Path:
    return paths.interim / CACHE_NAME


def load_cache(paths) -> dict:
    p = cache_path(paths)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def save_cache(paths, cache: dict) -> None:
    cache_path(paths).write_text(json.dumps(cache), encoding='utf-8')


def names(paths) -> list[str]:
    """Усі назви сполук із клінічних джерел, для яких потрібні структури."""
    s: set[str] = set()
    for dataset, col in NAME_COLUMNS.items():
        f = paths.raw / f'{dataset}.csv'
        if f.exists():
            s |= set(pd.read_csv(f)[col].astype(str).str.strip())
    lt = paths.interim / 'livertox.csv'
    if lt.exists():
        s |= set(pd.read_csv(lt)['name'])
    return sorted(n for n in s if n and n != 'nan')


def query(name: str) -> dict | None | str:
    """Структура за назвою. None — не знайдено, 'ERR' — збій (можна повторити)."""
    url = ('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'
           + urllib.parse.quote(name) + '/property/SMILES/JSON')
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                p = json.load(r)['PropertyTable']['Properties'][0]
            return {'cid': p['CID'],
                    'smiles': p.get('SMILES') or p.get('IsomericSMILES')
                    or p.get('CanonicalSMILES')}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return 'ERR'


def main(argv: list[str] | None = None) -> int:
    from ...core import Paths, load_config

    paths = Paths.from_cfg(load_config(argv[0] if argv else None))
    cache = load_cache(paths)
    todo = [n for n in names(paths) if n not in cache or cache[n] == 'ERR']
    print(f'потрібно отримати: {len(todo)}')
    for i, n in enumerate(todo):
        cache[n] = query(n)
        time.sleep(RATE_DELAY)
        if i % 100 == 0:
            save_cache(paths, cache)
            print(i, flush=True)
    save_cache(paths, cache)
    ok = sum(1 for v in cache.values() if isinstance(v, dict))
    print(f'розпізнано {ok} із {len(cache)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
