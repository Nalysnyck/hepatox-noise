/**
 * Схема моделі: джерела ознак ліворуч, стрілки, верхній рівень праворуч.
 *
 * Три рішення щодо вигляду, кожне з причини:
 *
 *  * стрілка стоїть у тому самому рядку сітки, що й її джерело, — інакше
 *    незрозуміло, що саме вона несе;
 *  * усі стрілки входять в один блок верхнього рівня, а не в окремі плитки:
 *    вектор ознак збирається цілком і подається цілим, і малювати стрілку до
 *    кожної метамоделі означало б показувати архітектуру, якої немає;
 *  * з метамоделей-регресорів показано лише обрану. Решта чотири брали участь
 *    у відборі архітектури, але у системі не працюють, і їхня присутність на
 *    схемі збивала б з пантелику.
 */
import type { BaseModelNode, MetaModelNode, Topology } from '../types';
import type { ModelProgress } from '../useRun';

/** Колір моделі — зі валідованої категоріальної палітри, по слоту. */
const SLOT: Record<string, string> = {
  rf: 'var(--s1)', xgb: 'var(--s2)', knn: 'var(--s3)',
  dmpnn: 'var(--s4)', chemberta: 'var(--s5)',
};

/** Регресори рівня шуму конкурують між собою; ці дві моделі — ні. */
const SIDE_TASKS = new Set(['type_clf', 'instance']);

export const ENSEMBLE_ID = 'ensemble';

export type Selection =
  | { kind: 'model'; id: string }
  | { kind: 'arrow'; id: string }
  | { kind: 'meta'; id: string }
  | { kind: 'ensemble' }
  | null;

interface Props {
  topology: Topology;
  selection: Selection;
  onSelect: (s: Selection) => void;
  /** Хід навчання: AUROC і стан кожної базової моделі, якщо прогін іде. */
  progress?: Record<string, ModelProgress>;
  /** Архітектура навченої метамоделі. */
  chosenArch?: string | null;
}

function same(a: Selection, kind: string, id?: string): boolean {
  if (!a) return false;
  if (a.kind !== kind) return false;
  return !('id' in a) || a.id === id;
}

export function ModelGraph({ topology, selection, onSelect, progress = {},
                             chosenArch }: Props) {
  const regressors = topology.meta_models.filter((m) => !SIDE_TASKS.has(m.id));
  const chosen = regressors.find((m) => m.id === chosenArch) ?? null;
  const sideTasks = topology.meta_models.filter((m) => SIDE_TASKS.has(m.id));

  // Джерела ознак — базові моделі плюс ансамбль у цілому. Один список, бо
  // кожному має відповідати рівно один рядок сітки й одна стрілка.
  const sources = [
    ...topology.base_models.map((m) => ({
      id: m.id, model: m, n: m.n_features,
      colour: SLOT[m.id] ?? 'var(--s7)',
    })),
    {
      id: ENSEMBLE_ID, model: null, n: topology.ensemble_features.length,
      colour: 'var(--s7)',
    },
  ];

  return (
    <div className="graph">
      <h4 style={{ gridColumn: 1, gridRow: 1 }}>
        Lower level — trained on the molecules
      </h4>
      <h4 style={{ gridColumn: 3, gridRow: 1 }}>Upper level</h4>

      {sources.map((s, i) => (
        <div key={s.id} className="graph-cell"
             style={{ gridColumn: 1, gridRow: i + 2 }}>
          {s.model ? (
            <BaseTile
              model={s.model}
              colour={s.colour}
              pressed={same(selection, 'model', s.id)}
              run={progress[s.id]}
              onClick={() => onSelect({ kind: 'model', id: s.id })}
            />
          ) : (
            <button
              type="button"
              className="node"
              aria-pressed={same(selection, 'ensemble')}
              onClick={() => onSelect({ kind: 'ensemble' })}
            >
              <span className="name">
                <span className="swatch" style={{ background: s.colour }}
                      aria-hidden="true" />
                The ensemble as a whole
              </span>
              <span className="meta">
                disagreement between models, spatial structure of the errors,
                clusters
              </span>
              <span className="count">
                {s.n} features that belong to no single model
              </span>
            </button>
          )}
        </div>
      ))}

      {sources.map((s, i) => (
        <button
          key={s.id}
          type="button"
          className="arrow"
          style={{ gridColumn: 2, gridRow: i + 2 }}
          aria-pressed={same(selection, 'arrow', s.id)}
          onClick={() => onSelect({ kind: 'arrow', id: s.id })}
          title={s.model
            ? `Behavioural features of ${s.model.title} that go to the upper level`
            : 'Features describing the ensemble as a whole'}
        >
          <span className="n">{s.n}</span>
          <span className="glyph" aria-hidden="true">──────▶</span>
        </button>
      ))}

      <div className="upper" style={{ gridColumn: 3,
                                      gridRow: `2 / span ${sources.length}` }}>
        <div className="vector">
          <span className="big">{topology.n_features || '—'}</span>
          <span>behavioural features in one vector</span>
          <span className="hint">
            The whole vector is the input. The upper level never sees the
            molecules — only how the ensemble behaved on them.
          </span>
        </div>

        {chosen ? (
          <MetaTile
            model={chosen}
            pressed={same(selection, 'meta', chosen.id)}
            chosen
            onClick={() => onSelect({ kind: 'meta', id: chosen.id })}
          />
        ) : (
          <p className="empty">
            No meta-model has been selected yet: train the model first.
          </p>
        )}

        {sideTasks.map((m) => (
          <MetaTile
            key={m.id}
            model={m}
            pressed={same(selection, 'meta', m.id)}
            chosen={false}
            onClick={() => onSelect({ kind: 'meta', id: m.id })}
          />
        ))}

        {!topology.trained && (
          <p className="hint">
            The models are not trained yet, so the arrows carry no feature
            lists: the diagram shows the structure, not the contents of the
            vector.
          </p>
        )}
      </div>
    </div>
  );
}

function BaseTile({ model, colour, pressed, run, onClick }: {
  model: BaseModelNode; colour: string; pressed: boolean;
  run?: ModelProgress; onClick: () => void;
}) {
  return (
    <button type="button" className="node" aria-pressed={pressed} onClick={onClick}>
      <span className="name">
        <span className="swatch" style={{ background: colour }} aria-hidden="true" />
        {model.title}
        {model.iterative && (
          <span className="pill" title="yields a per-epoch learning trajectory">
            iterative
          </span>
        )}
      </span>
      <span className="meta">input: {model.representation}</span>
      <span className="count">
        {model.n_features} behavioural features
        {run && (
          <>
            {' · '}
            {run.auroc !== null
              ? `AUROC ${(run.auroc * 100).toFixed(1)} %`
              : 'training'}
            {run.folds.length > 0 && ` (${run.folds.length} folds)`}
            {run.state === 'done' ? ' ✓' : ''}
          </>
        )}
      </span>
      {run && run.auroc !== null && (
        <span className="bar">
          <span style={{ width: `${Math.max(0, Math.min(1, run.auroc)) * 100}%`,
                         background: colour }} />
        </span>
      )}
    </button>
  );
}

function MetaTile({ model, pressed, chosen, onClick }: {
  model: MetaModelNode; pressed: boolean; chosen: boolean; onClick: () => void;
}) {
  return (
    <button
      type="button"
      className="node meta-node"
      aria-pressed={pressed}
      data-chosen={chosen}
      onClick={onClick}
    >
      <span className="name">
        {model.title}
        {chosen && <span className="pill ok">in use</span>}
      </span>
      {model.estimator && (
        <span className="impl"
              title={model.estimator_note
                ? `the class that is actually fitted — ${model.estimator_note}`
                : 'the class that is actually fitted'}>
          <code>{model.estimator}</code>
        </span>
      )}
      <span className="meta">estimates: {model.task}</span>
      <span className="count">returns: {model.output}</span>
    </button>
  );
}
