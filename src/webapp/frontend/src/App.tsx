/**
 * Каркас застосунку: панель вкладок зверху, вміст під нею.
 *
 * Вкладок чотири, і порядок відповідає порядку роботи: дані -> модель і
 * прогін -> результати -> методика.
 *
 * Поточна вкладка й вибраний прогін тримаються в адресі (`#/вкладка/прогін`):
 * без цього перезавантаження сторінки губило б контекст, а посилання на
 * конкретний результат не можна було б надіслати.
 */
import { useCallback, useEffect, useState } from 'react';

import { api } from './api';
import { DatasetTab } from './tabs/DatasetTab';
import { MethodTab } from './tabs/MethodTab';
import { ResultsTab } from './tabs/ResultsTab';
import { TrainingTab } from './tabs/TrainingTab';
import type { ModelState, Run } from './types';

type TabId = 'data' | 'model' | 'results' | 'method';

const TABS: { id: TabId; title: string; num: number }[] = [
  { id: 'data', title: 'Data', num: 1 },
  { id: 'model', title: 'Model & run', num: 2 },
  { id: 'results', title: 'Results', num: 3 },
  { id: 'method', title: 'Methodology', num: 4 },
];

const RUN_LABEL: Record<string, string> = {
  ingest: 'intake', train: 'training', evaluate: 'testing',
  diagnose: 'diagnosis',
};

function readHash(): { tab: TabId; run: string | null } {
  const m = /^#\/([a-z]+)(?:\/([^/]+))?/.exec(window.location.hash);
  const tab = TABS.find((t) => t.id === m?.[1])?.id ?? 'data';
  return { tab, run: m?.[2] ?? null };
}

function writeHash(tab: TabId, run: string | null): void {
  const next = run ? `#/${tab}/${run}` : `#/${tab}`;
  if (window.location.hash !== next) window.location.hash = next;
}

export function App() {
  const [{ tab, run }, setRoute] = useState(readHash);
  const [runs, setRuns] = useState<Run[]>([]);
  const [model, setModel] = useState<ModelState | null>(null);

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const refresh = useCallback(() => {
    api.runs().then(setRuns).catch(() => undefined);
    api.model().then(setModel).catch(() => undefined);
  }, []);

  // Стан моделі й перелік прогонів оновлюються разом: прогін навчання
  // змінює стан моделі, і показувати їх неузгодженими не можна.
  useEffect(() => {
    refresh();
    const id = window.setInterval(refresh, 4000);
    return () => window.clearInterval(id);
  }, [refresh]);

  const go = useCallback((next: TabId, nextRun?: string | null) => {
    const r = nextRun === undefined ? run : nextRun;
    writeHash(next, r);
    setRoute({ tab: next, run: r });
  }, [run]);

  const active = runs.find((r) => r.status === 'running') ?? null;

  // Прогін, що вже виконується, підхоплюється сам. Інакше після
  // перезавантаження сторінки (або коли прогін запущено з іншої вкладки)
  // у шапці видно «training», а вкладка прогону каже «No run selected» —
  // робота йде, а екран мовчить, і це не відрізнити від зависання.
  useEffect(() => {
    if (active && !run) {
      writeHash('model', active.run_id);
      setRoute((r) => ({ tab: r.tab, run: active.run_id }));
    }
  }, [active, run]);

  const onRunStarted = useCallback((runId: string) => {
    writeHash('model', runId);
    setRoute({ tab: 'model', run: runId });
    refresh();
  }, [refresh]);

  return (
    <div className="app">
      <nav className="tabbar" role="tablist" aria-label="Sections">
        <div className="brand">
          Label noise
          <small>hepatotoxicity</small>
        </div>

        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            className="tab"
            aria-selected={tab === t.id}
            onClick={() => go(t.id)}
          >
            <span className="num" aria-hidden="true">{t.num}</span>
            {t.title}
          </button>
        ))}

        <span className="spacer" />

        <div className="tools">
          {active && (
            <button type="button" className="pill run"
                    onClick={() => go('model', active.run_id)}
                    title="Go to the running job">
              {RUN_LABEL[active.pipeline] ?? active.pipeline}
              {' · '}{Math.round(active.elapsed_s)} s
            </button>
          )}
          {model && !model.trained && (
            <span className="pill bad" title="Diagnosis needs a trained model">
              not trained
            </span>
          )}
          {model?.trained && (model.pinned?.datasets?.length ? (
            <span className="pill ok"
                  title={`Trained on: ${model.pinned.datasets.join(', ')}`}>
              trained on {model.pinned.datasets.length} datasets
            </span>
          ) : (
            <span className="pill warn"
                  title="The model works, but no record says what it was trained on">
              training set not recorded
            </span>
          ))}
        </div>
      </nav>

      <div className="main" role="tabpanel">
        {tab === 'data' && (
          <DatasetTab
            model={model}
            onRunStarted={onRunStarted}
            onChanged={refresh}
            busy={active !== null}
          />
        )}
        {tab === 'model' && (
          <TrainingTab runId={run} model={model} onRunStarted={onRunStarted} />
        )}
        {tab === 'results' && (
          <ResultsTab runId={run} onOpenRun={(id) => go('results', id)} />
        )}
        {tab === 'method' && <MethodTab model={model} />}
      </div>
    </div>
  );
}
