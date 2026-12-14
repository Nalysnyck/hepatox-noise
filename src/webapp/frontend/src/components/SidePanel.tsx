/**
 * Бічна панель праворуч: що саме обрано у схемі моделі.
 *
 * Для стрілки показує перелік переданих ознак, згрупований за блоками п. 2.3.2,
 * і пояснює кожен блок питанням, на яке він відповідає. Без цього перелік на
 * 28 назв виду `rel_dyn_dmpnn_aum_mean` нічого не повідомляє.
 */
import { useMemo } from 'react';

import type { Topology } from '../types';
import type { MetaMetric, ModelProgress } from '../useRun';
import { ENSEMBLE_ID } from './ModelGraph';
import type { Selection } from './ModelGraph';

interface Props {
  topology: Topology;
  selection: Selection;
  onClose: () => void;
  progress?: Record<string, ModelProgress>;
  metaMetrics?: MetaMetric[];
}

/** Розбирає `rel_dyn_dmpnn_aum_mean` без звернення до сервера. */
function parse(name: string, topology: Topology) {
  const norm = name.startsWith('rel_') ? 'rel' : name.startsWith('abs_') ? 'abs' : null;
  const core = norm ? name.slice(4) : name;
  const block = topology.blocks.find((b) => core.startsWith(b.prefix)) ?? null;
  const rest = block ? core.slice(block.prefix.length) : core;
  const model = topology.base_models.find((m) => rest.startsWith(`${m.id}_`)) ?? null;
  const quantity = model ? rest.slice(model.id.length + 1) : rest;
  return { norm, block, model, quantity };
}

export function SidePanel({ topology, selection, onClose, progress = {},
                            metaMetrics = [] }: Props) {
  if (!selection) return null;

  if (selection.kind === 'meta') {
    const m = topology.meta_models.find((x) => x.id === selection.id);
    if (!m) return null;
    const mine = metaMetrics.filter((x) => x.arch === m.id || x.metric);
    return (
      <aside className="panel" aria-label={`Model ${m.title}`}>
        <Header title={m.title} sub="upper-level model" onClose={onClose} />
        <div className="card">
          {m.estimator && (
            <>
              <h4>Implementation</h4>
              <p className="impl-line"><code>{m.estimator}</code></p>
              {m.estimator_note && <p className="hint">{m.estimator_note}</p>}
              {m.wraps && (
                <p className="hint">
                  Built on{' '}
                  {topology.meta_models.find((x) => x.id === m.wraps)?.title
                    ?? m.wraps}
                  , which competed as a candidate in its own right.
                </p>
              )}
            </>
          )}
          <h4>Task</h4>
          <p>{m.task}</p>
          <h4>Output</h4>
          <p>{m.output}</p>
          {m.note && <><h4>What sets it apart</h4><p>{m.note}</p></>}
        </div>
        <div className="card">
          <h4>Input</h4>
          <p className="hint">
            {m.id === 'instance'
              ? 'Features of a single molecule: its loss, how it was learned, '
                + 'how consistent it is with its neighbours in chemical space.'
              : `The ensemble behaviour vector — ${topology.n_features || '—'} `
                + 'features, normalised against the baseline profile (eq. 2.1).'}
          </p>
        </div>
        {mine.length > 0 && (
          <div className="card">
            <h4>Metrics from this run</h4>
            <div className="log">
              {mine.map((x, i) => (
                <div className="line" key={i}>
                  <span className="t" />
                  <span className="k">{x.arch ?? x.metric}</span>
                  <span className="m">{x.message}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </aside>
    );
  }

  const isEnsemble = selection.kind === 'ensemble'
    || (selection.kind === 'arrow' && selection.id === ENSEMBLE_ID);
  const model = isEnsemble
    ? null
    : topology.base_models.find((x) => x.id === selection.id) ?? null;
  if (!isEnsemble && !model) return null;

  const features = isEnsemble ? topology.ensemble_features : model!.features;
  const run = model ? progress[model.id] : undefined;
  const asArrow = selection.kind === 'arrow';

  return (
    <PanelBody
      title={isEnsemble ? 'The ensemble as a whole' : model!.title}
      sub={asArrow
        ? 'what travels to the upper level'
        : isEnsemble ? 'features that belong to no single model'
                     : 'lower-level model'}
      onClose={onClose}
      topology={topology}
      features={features}
      model={model}
      run={run}
      asArrow={asArrow}
    />
  );
}

function PanelBody({ title, sub, onClose, topology, features, model, run, asArrow }: {
  title: string; sub: string; onClose: () => void; topology: Topology;
  features: string[];
  model: Topology['base_models'][number] | null;
  run?: ModelProgress; asArrow: boolean;
}) {
  const grouped = useMemo(() => {
    const by = new Map<string, { title: string; number: number; question: string;
                                 thesisTitle: string;
                                 items: { name: string; quantity: string }[] }>();
    for (const f of features) {
      const p = parse(f, topology);
      const key = p.block?.id ?? 'other';
      if (!by.has(key)) {
        by.set(key, {
          title: p.block?.title ?? 'Other',
          number: p.block?.thesis_block ?? 99,
          thesisTitle: p.block?.thesis_title ?? '',
          question: p.block?.question ?? '',
          items: [],
        });
      }
      by.get(key)!.items.push({ name: f, quantity: p.quantity });
    }
    return [...by.values()].sort((a, b) => a.number - b.number);
  }, [features, topology]);

  return (
    <aside className="panel" aria-label={title}>
      <Header title={title} sub={sub} onClose={onClose} />

      {model && (
        <div className="card">
          <h4>Input representation</h4>
          <p>{model.representation}</p>
          <h4>Method family</h4>
          <p>{model.family}</p>
          {model.note && <><h4>Why this one</h4><p>{model.note}</p></>}
        </div>
      )}

      {run && (
        <div className="card">
          <h4>Training progress in this run</h4>
          <div className="row">
            <div className="metric">
              <span className="label">mean AUROC</span>
              <span className="value">
                {run.auroc !== null ? `${(run.auroc * 100).toFixed(1)} %` : '—'}
              </span>
              <span className="sub">over {run.folds.length} folds</span>
            </div>
          </div>
          {run.folds.length > 0 && (
            <div className="scroll" style={{ maxHeight: 190, marginTop: 10 }}>
              <table>
                <thead>
                  <tr><th>Fold</th><th className="num">AUROC</th>
                    <th className="num">bACC</th><th className="num">log-loss</th></tr>
                </thead>
                <tbody>
                  {run.folds.map((f, i) => (
                    <tr key={i}>
                      <td>{f.fold}</td>
                      <td className="num">{fmt(f.auroc)}</td>
                      <td className="num">{fmt(f.bacc)}</td>
                      <td className="num">{fmt(f.logloss)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <div className="card">
        <h4>
          {asArrow ? 'Features going to the upper level' : 'Behavioural features'}
          {' — '}{features.length}
        </h4>
        {features.length === 0 ? (
          <p className="hint">
            The list appears once the meta-model is trained: the features are
            read from the trained model, not from a list in the code.
          </p>
        ) : (
          grouped.map((g) => (
            <section key={g.title} style={{ marginBottom: 12 }}>
              <h4>Block {g.number}. {g.title} — {g.items.length}</h4>
              {g.thesisTitle && g.thesisTitle !== g.title && (
                <p className="hint" style={{ margin: '0 0 2px' }}>
                  in the thesis: {g.thesisTitle}
                </p>
              )}
              {g.question && <p className="hint" style={{ margin: '2px 0 6px' }}>
                answers: {g.question}
              </p>}
              <div className="featurelist">
                {g.items.map((it) => (
                  <div className="feature" key={it.name}>
                    <span>{it.name}</span>
                    <span className="q">{it.quantity}</span>
                  </div>
                ))}
              </div>
            </section>
          ))
        )}
      </div>
    </aside>
  );
}

function Header({ title, sub, onClose }: { title: string; sub: string;
                                           onClose: () => void }) {
  return (
    <header>
      <div>
        <h3>{title}</h3>
        <div className="sub">{sub}</div>
      </div>
      <button type="button" className="ghost" onClick={onClose}
              aria-label="Close panel">✕</button>
    </header>
  );
}

function fmt(v: number): string {
  return Number.isFinite(v) ? v.toFixed(3) : '—';
}
