/**
 * Вкладка «Модель і прогін»: схема моделі, хід виконання, журнал.
 *
 * Схема моделі тут не ілюстрація: ознаки на стрілках беруться з навченої
 * метамоделі, а стан плиток і кроків — із подій поточного прогону. Через це
 * одна вкладка відповідає і на питання «як влаштована система», і на питання
 * «що вона робить саме зараз».
 */
import { useEffect, useState } from 'react';

import { ApiError, api } from '../api';
import { ModelGraph, type Selection } from '../components/ModelGraph';
import { PipelineFlow } from '../components/PipelineFlow';
import { SidePanel } from '../components/SidePanel';
import type { ModelState, Pipeline, Topology } from '../types';
import { useRun } from '../useRun';

const KIND_LABEL: Record<string, string> = {
  'run.started': 'run', 'run.finished': 'run', 'run.failed': 'run',
  'step.started': 'step', 'step.progress': 'step', 'step.finished': 'step',
  'step.skipped': 'step', 'step.failed': 'step',
  'model.fold': 'fold', 'model.metrics': 'model',
  'meta.iteration': 'iteration', 'meta.metrics': 'metric',
  artifact: 'file', log: 'message',
};

interface Props {
  runId: string | null;
  model: ModelState | null;
  onRunStarted: (runId: string) => void;
}

export function TrainingTab({ runId, model, onRunStarted }: Props) {
  const [topology, setTopology] = useState<Topology | null>(null);
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [selection, setSelection] = useState<Selection>(null);
  const [error, setError] = useState<string | null>(null);
  const run = useRun(runId);

  useEffect(() => {
    api.topology().then(setTopology).catch((e: Error) => setError(e.message));
    api.pipelines().then(setPipelines).catch(() => undefined);
  }, []);

  // Після завершення навчання склад ознак змінюється — перечитуємо схему.
  useEffect(() => {
    if (run.status === 'ok') api.topology().then(setTopology).catch(() => undefined);
  }, [run.status]);

  const activePipeline = pipelines.find(
    (p) => p.id === (typeof run.events[0]?.payload.pipeline === 'string'
      ? (run.events[0]!.payload.pipeline as string) : null));

  const startTraining = async () => {
    setError(null);
    try {
      onRunStarted((await api.trainReference()).run_id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const cancel = async () => {
    if (!runId) return;
    try {
      await api.cancel(runId);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  return (
    <>
      <div className="content">
        <div className="between" style={{ marginBottom: 14 }}>
          <div>
            <h1>Model &amp; run</h1>
            <p className="hint" style={{ margin: 0 }}>
              {topology?.trained
                ? <>Built from the trained model: {topology.n_features} behavioural
                    features, architecture <code>{topology.arch}</code>.</>
                : 'Nothing is trained yet — the diagram shows the structure only.'}
            </p>
          </div>
          <div className="row tight">
            {run.status === 'running' ? (
              <>
                <span className="pill run">running</span>
                <button type="button" className="danger" onClick={cancel}>
                  Cancel
                </button>
              </>
            ) : !model?.trained ? (
              <button type="button" className="primary" onClick={startTraining}
                      title="Full training: the noise grid over every reference dataset">
                Start training
              </button>
            ) : null}
          </div>
        </div>

        {error && <div className="note bad">{error}</div>}

        {run.status === 'running' && (
          <div className="note">
            Full training takes hours: for every reference dataset the system
            walks the grid of noise type × level × repeat, and trains all five
            base models on each combination. Combinations already computed come
            from cache, so the run can be interrupted and resumed.
          </div>
        )}

        {/* --------------------------------------------- схема моделі */}
        <section className="card">
          <h2>Architecture</h2>
          <p className="hint">
            Click a model to see the features extracted from it. Click an{' '}
            <strong>arrow</strong> to see the same from the other side: what
            exactly travels to the upper level. The panel opens on the right.
          </p>
          {topology ? (
            <ModelGraph
              topology={topology}
              selection={selection}
              onSelect={(s) => setSelection(
                s && selection && s.kind === selection.kind
                && (!('id' in s) || !('id' in selection) || s.id === selection.id)
                  ? null : s)}
              progress={run.models}
              chosenArch={topology.arch}
            />
          ) : (
            <p className="empty">loading the diagram…</p>
          )}
        </section>

        {/* -------------------------------------------- блоки ознак */}
        {topology && (
          <section className="card">
            <h2>Blocks of behavioural features</h2>
            <p className="hint">
              Nine blocks grouped by the source of the signal rather than by
              model: each answers a separate question about the labelling.
            </p>
            <div className="scroll" style={{ maxHeight: 420 }}>
              <table>
                <thead>
                  <tr>
                    <th>Block</th><th>Question</th>
                    <th className="num">Features</th><th>Prefix</th>
                  </tr>
                </thead>
                <tbody>
                  {topology.blocks.map((b) => (
                    <tr key={b.id}>
                      <td>
                        {b.thesis_block}. {b.title}
                        {b.thesis_title !== b.title && (
                          <span className="hint" style={{ display: 'block' }}>
                            {b.thesis_title}
                          </span>
                        )}
                      </td>
                      <td className="hint">{b.question}</td>
                      <td className="num">{b.n_features}</td>
                      <td><code>{b.prefix}</code></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* --------------------------------------------- хід прогону */}
        {runId && (
          <>
            {run.iteration && (
              <section className="card">
                <h2>Current iteration</h2>
                <p>{run.iteration.message}</p>
                {run.iteration.fraction !== null && (
                  <span className="bar">
                    <span style={{ width: `${Math.round(run.iteration.fraction * 100)}%` }} />
                  </span>
                )}
              </section>
            )}

            {run.modelList.length > 0 && (
              <section className="card">
                <h2>Base models in this run</h2>
                <div className="grid three">
                  {run.modelList.map((m) => (
                    <div className="metric" key={m.model}>
                      <span className="label">{m.model}</span>
                      <span className="value">
                        {m.auroc !== null ? `${(m.auroc * 100).toFixed(1)} %` : '…'}
                      </span>
                      <span className="sub">
                        AUROC over {m.folds.length} folds
                        {m.state === 'done' ? ' · done' : ''}
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {run.metaMetrics.length > 0 && (
              <section className="card">
                <h2>Upper level</h2>
                <div className="log">
                  {run.metaMetrics.map((m, i) => (
                    <div className="line" key={i}>
                      <span className="t" />
                      <span className="k">{m.arch ?? m.metric ?? '—'}</span>
                      <span className="m">{m.message}</span>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {activePipeline && (
              <section className="card">
                <h2>Run steps</h2>
                <PipelineFlow pipeline={activePipeline} steps={run.steps}
                              showIo={false} />
              </section>
            )}

            <section className="card">
              <div className="between">
                <h2>Event log</h2>
                <span className="hint">{run.lastSeq} events</span>
              </div>
              <div className="log">
                {run.events.slice().reverse().map((e) => (
                  <div className={`line${e.kind.endsWith('failed') ? ' fail' : ''}`}
                       key={e.seq}>
                    <span className="t">
                      {new Date(e.ts * 1000).toLocaleTimeString('en-GB')}
                    </span>
                    <span className="k">{KIND_LABEL[e.kind] ?? e.kind}</span>
                    <span className="m">
                      {e.step ? `${e.step}: ` : ''}{e.message}
                    </span>
                  </div>
                ))}
                {run.events.length === 0 && <p className="empty">no events yet</p>}
              </div>
            </section>
          </>
        )}

        {!runId && (
          <section className="card">
            <h2>No run selected</h2>
            <p className="hint">
              Start a diagnosis from the Data tab, or training with the button
              above — the progress will appear here.
            </p>
          </section>
        )}
      </div>

      {topology && (
        <SidePanel
          topology={topology}
          selection={selection}
          onClose={() => setSelection(null)}
          progress={run.models}
          metaMetrics={run.metaMetrics}
        />
      )}
    </>
  );
}
