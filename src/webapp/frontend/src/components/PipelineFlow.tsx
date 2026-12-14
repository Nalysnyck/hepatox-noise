/**
 * Послідовність кроків обробки.
 *
 * Схема приходить із сервера (`Pipeline.to_json()`), а не описана тут: інакше
 * вона розійшлася б із тим, що насправді виконується. Стан кроків — із подій
 * прогону; без прогону показується та сама послідовність як план, бо
 * користувач має бачити, що станеться, **до** запуску.
 */
import type { Pipeline } from '../types';
import type { StepProgress } from '../useRun';

const MARK: Record<string, string> = {
  waiting: '·', running: '•', done: '✓', skipped: '↷', failed: '✕',
};

function label(p: StepProgress | undefined): string {
  if (!p) return '';
  if (p.state === 'done' && p.elapsed !== null) return `${p.elapsed.toFixed(1)} s`;
  if (p.state === 'skipped') return 'from cache';
  if (p.state === 'running') {
    if (p.done !== undefined && p.total) return `${p.done}/${p.total}`;
    if (p.fraction !== null) return `${Math.round(p.fraction * 100)} %`;
    return 'running';
  }
  if (p.state === 'failed') return 'failed';
  return '';
}

interface Props {
  pipeline: Pipeline;
  steps?: Record<string, StepProgress>;
  onSelect?: (stepId: string) => void;
  selected?: string | null;
  /** Показувати входи й виходи кроків — корисно для розуміння зв'язків. */
  showIo?: boolean;
}

export function PipelineFlow({ pipeline, steps = {}, onSelect, selected,
                               showIo = true }: Props) {
  return (
    <div className="flow">
      {pipeline.groups.map((g, gi) => (
        <section className="flow-group" key={`${g.id}-${gi}`}>
          {g.id && <h4>{g.title}</h4>}
          <div className="flow-steps">
            {g.steps.map((s) => {
              const p = steps[s.id];
              const state = p?.state ?? 'waiting';
              const index = pipeline.steps.findIndex((x) => x.id === s.id);
              const Tag = onSelect ? 'button' : 'div';
              return (
                <Tag
                  key={s.id}
                  className={`step ${state}${selected === s.id ? ' selected' : ''}`}
                  {...(onSelect
                    ? { type: 'button' as const, onClick: () => onSelect(s.id),
                        'aria-pressed': selected === s.id }
                    : {})}
                >
                  <span className="mark" aria-hidden="true">
                    {state === 'waiting' ? index + 1 : MARK[state]}
                  </span>
                  <span>
                    <span className="title">
                      {s.title}
                      {s.optional && (
                        <span className="pill" style={{ marginLeft: 8 }}>
                          optional
                        </span>
                      )}
                    </span>
                    <span className="desc">{s.description}</span>
                    {/* Повідомлення події для журналу містить назву кроку, бо там
                        її більше нізвідки взяти. Тут вона вже є в заголовку,
                        тому такий повтор не показуємо. */}
                    {p?.message && state !== 'waiting'
                      && !p.message.startsWith(s.title) && (
                      <span className="desc" style={{ color: 'var(--ink)' }}>
                        {p.message}
                      </span>
                    )}
                    {showIo && (s.requires.length > 0 || s.produces.length > 0) && (
                      <span className="io">
                        {s.requires.length > 0 && <>needs: {s.requires.join(', ')}</>}
                        {s.requires.length > 0 && s.produces.length > 0 && ' → '}
                        {s.produces.length > 0 && <>yields: {s.produces.join(', ')}</>}
                      </span>
                    )}
                    {p?.state === 'running' && p.fraction !== null && (
                      <span className="bar" style={{ marginTop: 6, display: 'block' }}>
                        <span style={{ width: `${Math.round(p.fraction * 100)}%` }} />
                      </span>
                    )}
                  </span>
                  <span className="side">{label(p)}</span>
                </Tag>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
