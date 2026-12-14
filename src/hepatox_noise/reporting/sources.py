"""Паспорт джерел даних: кінцева точка, правило бінаризації, залежності.

Навіщо. Рецензія вимагає для кожного джерела посилання, версію або дату
вивантаження, кінцеву точку й правило перетворення сирих категорій на два
класи. У записці цього немає, і три наслідки з цього вже видно в тексті.

**Кінцеві точки змішано.** DILIrank і DILIst анотують **клінічний ризик
ураження печінки** в людини за документами FDA. Tox21 SR-MMP міряє
**активність сполуки в аналізі** мітохондріального мембранного потенціалу на
клітинній лінії. Це різні величини; текст подає їх як взаємозамінні мітки
гепатотоксичності, і твердження про «рівень шуму розмітки гепатотоксичності»
виходить різним за змістом для клінічних і для інструментальних наборів.

**Джерела не незалежні.** DILIst і DILIrank 2.0 похідні від DILIrank: перший
включає його мітки, другий є його переглядом. Голосування трьох таких джерел
не є голосуванням трьох незалежних свідчень, а висока узгодженість між ними
не є свідченням відсутності шуму. Поле `derives_from` фіксує це в даних, а не
лише в примітці.

**Правило бінаризації ніде не записане.** Для DILIrank воно живе у функції
`_binarize_dili` і зводить чотири категорії до двох, а Ambiguous — до
відсутності мітки. Тут це правило наведено в тому самому вигляді, у якому
його виконує код, і тест звіряє одне з одним.

Числа цей модуль не вигадує: обсяги беруться з `counts_chain.csv`, перелік
аналізів — з `02_interim/assay_panel.csv`, зведення панелей — з
`panel_build_summary.json`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from hepatox_noise.core import Paths

#: Що саме міряє джерело. Розрізнення, якого в записці немає.
CLINICAL = 'клінічний ризик ураження печінки в людини'
ASSAY = 'активність сполуки в клітинному аналізі'
ANNOTATION = 'експертна анотація ймовірності ураження (без бінарної мітки)'


@dataclass
class Source:
    """Паспорт одного джерела."""

    key: str
    title: str
    endpoint: str
    #: Звідки взято. Для PubChem — кінцева точка API, для решти — сторінка.
    origin: str
    #: Сирий файл у шарі 01_raw, за яким відтворюється набір.
    raw_file: str
    #: Правило перетворення сирих категорій на два класи, словами.
    rule: str
    #: Як трактуються записи без бінарної мітки.
    unlabeled: str
    #: Ключі джерел, від яких це залежить за побудовою.
    derives_from: tuple[str, ...] = ()
    #: Примітка про версію або дату вивантаження.
    version: str = ''
    extra: dict[str, Any] = field(default_factory=dict)


#: Реєстр джерел. Правила бінаризації відповідають
#: `preprocessing.standardize.load_sources` і звіряються тестом.
SOURCES: tuple[Source, ...] = (
    Source(
        key='dilirank',
        title='DILIrank',
        endpoint=CLINICAL,
        origin='FDA/NCTR LTKB, таблиця DILIrank; структури дорозв\'язано через '
               'PubChem PUG REST за назвою сполуки',
        raw_file='01_raw/dilirank.csv (із 00_external/dilirank_v1_v2.xlsx)',
        rule='vMost-, Most-, vLess-, Less-DILI-Concern -> 1; No-DILI-Concern -> 0',
        unlabeled='Ambiguous DILI-concern -> мітки немає; такі структури '
                  'позначено прапорцем ambiguous і в навчання вони не входять',
        version='версія 1 (стовпець vDILIConcern)',
    ),
    Source(
        key='dilirank2',
        title='DILIrank 2.0',
        endpoint=CLINICAL,
        origin='та сама таблиця LTKB, стовпець версії 2',
        raw_file='01_raw/dilirank2.csv (із 00_external/dilirank_v1_v2.xlsx)',
        rule='те саме правило, що для DILIrank (стовпець vDILI-Concern)',
        unlabeled='Ambiguous -> мітки немає',
        derives_from=('dilirank',),
        version='версія 2; є переглядом версії 1, а не незалежною анотацією',
    ),
    Source(
        key='dilist',
        title='DILIst',
        endpoint=CLINICAL,
        origin='FDA/NCTR, таблиця DILIst',
        raw_file='01_raw/dilist.csv (із 00_external/dilist.xlsx)',
        rule='стовпець DILIst Classification уже бінарний: 1 -> 1, 0 -> 0',
        unlabeled='записів без мітки немає',
        derives_from=('dilirank',),
        version='включає мітки DILIrank і доповнює їх з інших джерел',
    ),
    Source(
        key='liew',
        title='Вибірка Liew',
        endpoint=CLINICAL,
        origin='опублікований набір Liew та співавторів',
        raw_file='01_raw/liew.csv (із 00_external/liew)',
        rule="стовпець class: 'positive' -> 1, інше -> 0",
        unlabeled='записів без мітки немає',
    ),
    Source(
        key='livertox',
        title='LiverTox',
        endpoint=ANNOTATION,
        origin='NIH LiverTox, категорія ймовірності (A–E)',
        raw_file='02_interim/livertox.csv (із 00_external/livertox)',
        rule='бінарної мітки не призначається: категорія ймовірності не є '
             'бінарною кінцевою точкою',
        unlabeled='усі записи без бінарної мітки; джерело використовується як '
                  'додаткова анотація, а не як базовий набір',
    ),
    Source(
        key='tox21_srmmp',
        title='Tox21 SR-MMP',
        endpoint=ASSAY,
        origin='Tox21, аналіз мітохондріального мембранного потенціалу '
               '(stress response, MMP)',
        raw_file='01_raw/tox21.csv (із 00_external/tox21.csv.gz)',
        rule='стовпець SR-MMP уже бінарний: 1 -> 1, 0 -> 0',
        unlabeled='записи з відсутнім SR-MMP вилучаються до стандартизації',
        version='кінцева точка одного аналізу, не клінічний ризик',
    ),
    Source(
        key='hepatox_pc',
        title='HepatoxPC',
        endpoint=ASSAY,
        origin='PubChem BioAssay, PUG REST; перелік аналізів — '
               '01_raw/hepatox_pc_assays.csv',
        raw_file='01_raw/hepatox_pc.csv',
        rule='консенсус аналізів панелі: частка активних результатів понад '
             'поріг -> 1, нижче -> 0',
        unlabeled='сполука, протестована менш ніж у мінімальній кількості '
                  'аналізів, або з частотою активності в зоні невизначеності, '
                  'лишається без мітки (ambiguous)',
    ),
    Source(
        key='hepatox_pc2',
        title='HepatoxPC 2',
        endpoint=ASSAY,
        origin='PubChem BioAssay, PUG REST; відбір аналізів — '
               '02_interim/assay_panel.csv',
        raw_file='01_raw/hepatox_pc2.csv',
        rule='те саме правило консенсусу на розширеній панелі',
        unlabeled='як у HepatoxPC',
    ),
)

#: Механістичні панелі: ключ набору -> механізм у `assay_panel.csv`.
PANELS = {
    'panel_mito': ('mito', 'мітохондріальна дисфункція'),
    'panel_membrane': ('membrane', 'ушкодження мембрани'),
    'panel_viability': ('viability', 'втрата життєздатності'),
    'panel_apoptosis': ('apoptosis', 'апоптоз'),
    'panel_other': ('other', 'інші відібрані аналізи печінкової панелі'),
}


def panel_source(key: str) -> Source:
    """Паспорт механістичної панелі."""
    mech, назва = PANELS[key]
    return Source(
        key=key,
        title=f'Панель: {назва}',
        endpoint=ASSAY,
        origin=f'PubChem BioAssay; аналізи з механізмом «{mech}» у '
               '02_interim/assay_panel.csv',
        raw_file=f'01_raw/{key}.csv',
        rule='консенсус аналізів цієї панелі за тим самим правилом, що '
             'для HepatoxPC',
        unlabeled='як у HepatoxPC',
        extra={'механізм': mech},
    )


def all_sources() -> list[Source]:
    return list(SOURCES) + [panel_source(k) for k in PANELS]


# ------------------------------------------------------------------- аналізи

def assay_table(paths: Paths) -> pd.DataFrame:
    """Відібрані аналізи з механізмом; порожня таблиця, якщо файлу немає."""
    p = Path(paths.interim) / 'assay_panel.csv'
    if not p.exists():
        return pd.DataFrame(columns=['aid', 'name', 'mechanism', 'selected'])
    d = pd.read_csv(p)
    return d[d['selected'].fillna(False).astype(bool)] if 'selected' in d else d


def aids_for(paths: Paths, mechanism: str) -> list[int]:
    d = assay_table(paths)
    if 'mechanism' not in d.columns:
        return []
    return sorted(int(a) for a in d.loc[d['mechanism'] == mechanism, 'aid'])


def panel_summary(paths: Paths) -> dict[str, Any]:
    p = Path(paths.interim) / 'panel_build_summary.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


# ------------------------------------------------------------------- обсяги

def stage_counts(paths: Paths) -> pd.DataFrame:
    """Ланцюжок підрахунків як широка таблиця (набір × етап)."""
    p = paths.reporting / 'counts_chain.csv'
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    wide = d.pivot_table(index='набір', columns='етап', values='значення',
                         aggfunc='first')
    # Порядок стовпців — порядок етапів опрацювання, а не алфавіт назв.
    # Алфавіт ставив «негативних» перед «сирих записів», і картка читалася
    # як випадковий перелік замість ланцюжка.
    порядок = (d.drop_duplicates('етап').set_index('етап')['порядок']
               .sort_values().index)
    return wide[[c for c in порядок if c in wide.columns]]


def dependency_note() -> str:
    """Один абзац про залежність джерел — для записки й для карток."""
    deps = [s for s in all_sources() if s.derives_from]
    if not deps:
        return ''
    парні = '; '.join(
        f'{s.title} похідний від ' + ', '.join(
            next(x.title for x in all_sources() if x.key == k)
            for k in s.derives_from)
        for s in deps)
    return (f'Джерела не є незалежними: {парні}. Тому голосування цих джерел '
            'не є голосуванням незалежних свідчень, а висока узгодженість між '
            'ними не є свідченням відсутності шуму розмітки.')


# --------------------------------------------------------- картки й таблиці

def card(paths: Paths, src: Source) -> str:
    """Картка одного джерела у Markdown."""
    counts = stage_counts(paths)
    лінії = [f'## {src.title} (`{src.key}`)', '']
    лінії += [
        f'**Кінцева точка.** {src.endpoint}',
        '',
        f'**Походження.** {src.origin}',
        '',
        f'**Сирий файл.** `{src.raw_file}`',
        '',
        f'**Правило бінаризації.** {src.rule}',
        '',
        f'**Записи без бінарної мітки.** {src.unlabeled}',
        '',
    ]
    if src.version:
        лінії += [f'**Версія.** {src.version}', '']
    if src.derives_from:
        назви = ', '.join(next(x.title for x in all_sources() if x.key == k)
                          for k in src.derives_from)
        лінії += [f'**Залежність за побудовою.** Похідний від: {назви}. '
                  'Мітки цих джерел не є незалежними свідченнями.', '']

    if src.key in counts.index:
        r = counts.loc[src.key]
        етапи = [(c, r[c]) for c in counts.columns if pd.notna(r[c])]
        if етапи:
            лінії += ['**Обсяги за етапами.**', '', '| Етап | Записів |',
                      '|---|---:|']
            лінії += [f'| {назва} | {int(v)} |' for назва, v in етапи]
            лінії += ['']

    mech = src.extra.get('механізм')
    if mech:
        aids = aids_for(paths, mech)
        if aids:
            лінії += [f'**Аналізи панелі ({len(aids)} AID).** '
                      + ', '.join(str(a) for a in aids), '']
        зв = panel_summary(paths).get(src.key, {})
        if зв:
            лінії += [
                '**Незалежна оцінка рівня шуму за міжаналізною розбіжністю.** '
                f"середня попарна розбіжність {зв.get('mean_pairwise_disagreement', 0):.4f}, "
                f"звідси ε₀ ≈ {зв.get('implied_epsilon', 0):.4f} "
                f"(обсяг на етапі збирання панелі: {зв.get('n_labeled', '—')} "
                'сполук із міткою — це етап до стандартизації структур, тому '
                'число більше за обсяг у таблиці вище)', '']
    if 'картка' in src.extra:
        лінії += [f"**Докладна картка.** `{src.extra['картка']}`", '']
    return '\n'.join(лінії)


HEADER = """# Джерела даних: кінцеві точки, правила розмітки, залежності

Файл **генерується** командою `make sources` з реєстру
`hepatox_noise.reporting.sources` і артефактів конвеєра. Правити його руками
немає сенсу: наступний запуск перезапише.

Навіщо він потрібен окремо від карток за зразком Datasheets for Datasets:
картка описує один набір докладно, а тут зведено рівно те, без чого обсяги й
мітки в записці не читаються однозначно — що саме міряє джерело, як його
категорії стають двома класами, що робиться із записами без мітки і які
джерела не є незалежними.

## Розрізнення кінцевих точок

Клінічні джерела анотують **ризик ураження печінки в людини** за документами
регулятора. Інструментальні джерела міряють **активність сполуки в
конкретному аналізі** на клітинній лінії. Це різні величини, і зведений
висновок про «рівень шуму розмітки гепатотоксичності» має для них різний
зміст: для клінічного набору це неузгодженість експертної анотації, для
інструментального — відтворюваність вимірювання.

"""


def write_doc(paths: Paths) -> Path:
    """Пише паспорт джерел у шар звітності.

    Це згенерований артефакт, а не джерело: він обчислюється з тих самих
    даних, що й решта звітів, тому лежить поряд з ними, а не в `docs/`.
    """
    out = paths.reporting / 'SOURCES.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    частини = [HEADER, '## Залежність джерел', '', dependency_note(), '']
    частини += [card(paths, s) for s in all_sources()]
    out.write_text('\n'.join(частини) + '\n', encoding='utf-8')
    return out
