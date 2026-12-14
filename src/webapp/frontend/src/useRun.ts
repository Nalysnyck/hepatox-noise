/**
 * Підписка на прогін: стан кроків, метрики моделей, журнал.
 *
 * Події приходять потоком SSE. Навмисно не «останнє повідомлення», а
 * накопичений стан: у вкладці тренування треба бачити і поточний крок, і
 * метрики кожної моделі по всіх уже пройдених згортках.
 *
 * Якщо потік обривається (сервер перезапустився, мережа), підписка добирає
 * пропущене звичайним запитом «усе після номера N» — тому нумерація подій і
 * потрібна.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { ApiError, api } from './api';
import type { RunEvent, RunStatus } from './types';

export type StepState = 'waiting' | 'running' | 'done' | 'skipped' | 'failed';

export interface StepProgress {
  state: StepState;
  message: string;
  fraction: number | null;
  elapsed: number | null;
  done?: number;
  total?: number;
}

export interface FoldMetric {
  fold: number;
  auroc: number;
  bacc: number;
  logloss: number;
}

export interface ModelProgress {
  model: string;
  state: 'started' | 'done';
  folds: FoldMetric[];
  /** Середній AUROC по завершених згортках — показник у плитці моделі. */
  auroc: number | null;
  lossCurve: number[] | null;
}

export interface MetaMetric {
  arch?: string;
  metric?: string;
  message: string;
  values: Record<string, number | string | boolean>;
}

export interface RunState {
  runId: string | null;
  status: RunStatus | 'idle';
  error: string | null;
  steps: Record<string, StepProgress>;
  models: Record<string, ModelProgress>;
  metaMetrics: MetaMetric[];
  iteration: { message: string; fraction: number | null; index: number | null } | null;
  artifacts: string[];
  events: RunEvent[];
  lastSeq: number;
}

const EMPTY: RunState = {
  runId: null, status: 'idle', error: null, steps: {}, models: {},
  metaMetrics: [], iteration: null, artifacts: [], events: [], lastSeq: 0,
};

/** Скільки подій тримати у вікні журналу. Повний журнал лишається на сервері. */
const LOG_WINDOW = 400;

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function reduce(state: RunState, ev: RunEvent): RunState {
  const s: RunState = {
    ...state,
    lastSeq: Math.max(state.lastSeq, ev.seq),
    events: [...state.events, ev].slice(-LOG_WINDOW),
  };
  const p = ev.payload;
  const step = ev.step;

  switch (ev.kind) {
    case 'run.started':
      return { ...s, status: 'running', error: null };
    case 'run.finished':
      return { ...s, status: 'running' };   // остаточний стан дає /runs/{id}
    case 'run.failed':
      return { ...s, status: 'failed', error: ev.message };
    case 'step.started':
      if (!step) return s;
      return { ...s, steps: { ...s.steps, [step]: {
        state: 'running', message: ev.message, fraction: null, elapsed: null } } };
    case 'step.progress':
    case 'meta.iteration': {
      if (!step) return s;
      const prev = s.steps[step];
      const fraction = num(p.fraction);
      const next: StepProgress = {
        state: prev?.state === 'done' ? 'done' : 'running',
        message: ev.message || prev?.message || '',
        fraction,
        elapsed: prev?.elapsed ?? null,
        done: num(p.done) ?? prev?.done,
        total: num(p.total) ?? prev?.total,
      };
      return {
        ...s,
        steps: { ...s.steps, [step]: next },
        iteration: ev.kind === 'meta.iteration'
          ? { message: ev.message, fraction, index: num(p.done) }
          : s.iteration,
      };
    }
    case 'step.finished':
      if (!step) return s;
      return { ...s, steps: { ...s.steps, [step]: {
        state: 'done', message: ev.message, fraction: 1,
        elapsed: num(p.elapsed_s) } } };
    case 'step.skipped':
      if (!step) return s;
      return { ...s, steps: { ...s.steps, [step]: {
        state: 'skipped', message: ev.message, fraction: 1, elapsed: null } } };
    case 'step.failed':
      if (!step) return s;
      return { ...s, steps: { ...s.steps, [step]: {
        state: 'failed', message: ev.message, fraction: null, elapsed: null } } };
    case 'model.metrics': {
      const id = String(p.model ?? '');
      if (!id) return s;
      const prev = s.models[id];
      const state = p.state === 'done' ? 'done' : 'started';
      return { ...s, models: { ...s.models, [id]: {
        model: id, state,
        folds: prev?.folds ?? [],
        auroc: prev?.auroc ?? null,
        lossCurve: prev?.lossCurve ?? null } } };
    }
    case 'model.fold': {
      const id = String(p.model ?? '');
      if (!id) return s;
      const prev = s.models[id];
      const fold: FoldMetric = {
        fold: num(p.fold) ?? 0,
        auroc: num(p.val_auroc) ?? NaN,
        bacc: num(p.val_bacc) ?? NaN,
        logloss: num(p.val_logloss) ?? NaN,
      };
      const folds = [...(prev?.folds ?? []), fold];
      const good = folds.map((f) => f.auroc).filter((v) => Number.isFinite(v));
      const curve = Array.isArray(p.val_loss_curve)
        ? (p.val_loss_curve as number[]) : prev?.lossCurve ?? null;
      return { ...s, models: { ...s.models, [id]: {
        model: id, state: prev?.state ?? 'started', folds,
        auroc: good.length ? good.reduce((a, b) => a + b, 0) / good.length : null,
        lossCurve: curve } } };
    }
    case 'meta.metrics': {
      const values: Record<string, number | string | boolean> = {};
      for (const [k, v] of Object.entries(p)) {
        if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean') {
          values[k] = v;
        }
      }
      return { ...s, metaMetrics: [...s.metaMetrics, {
        arch: typeof p.arch === 'string' ? p.arch : undefined,
        metric: typeof p.metric === 'string' ? p.metric : undefined,
        message: ev.message, values }] };
    }
    case 'artifact':
      return { ...s, artifacts: [...s.artifacts, String(p.path ?? ev.message)] };
    default:
      return s;
  }
}

export function useRun(runId: string | null) {
  const [state, setState] = useState<RunState>(EMPTY);
  const seqRef = useRef(0);

  // Скидання при зміні прогону: інакше кроки попереднього лишалися б на екрані.
  useEffect(() => {
    seqRef.current = 0;
    setState(runId ? { ...EMPTY, runId, status: 'running' } : EMPTY);
  }, [runId]);

  const apply = useCallback((evs: RunEvent[]) => {
    if (!evs.length) return;
    setState((prev) => evs.reduce(reduce, prev));
    const last = evs[evs.length - 1];
    if (last) seqRef.current = Math.max(seqRef.current, last.seq);
  }, []);

  useEffect(() => {
    if (!runId) return;
    let closed = false;
    let source: EventSource | null = null;
    let timer: number | undefined;
    // Скільки разів поспіль не вдалося під'єднатися. Без обмеження підписка
    // довбила сервер кожні 1,2 с нескінченно: прогін із попереднього запуску
    // сервера цей процес не знає, обидва запити відповідають 404, і цикл
    // «не вийшло -> спробувати знову» не мав виходу. Вкладка при цьому вічно
    // лишалася порожньою, і причини на екрані не було.
    let failures = 0;
    const MAX_RETRIES = 5;

    const giveUp = (message: string) => {
      closed = true;
      source?.close();
      setState((prev) => ({ ...prev, status: 'failed', error: message }));
    };

    const finish = async () => {
      try {
        const r = await api.run(runId);
        if (!closed) {
          setState((prev) => ({ ...prev, status: r.status, error: r.error }));
        }
      } catch {
        /* стан з'ясується при наступному оновленні переліку прогонів */
      }
    };

    const connect = () => {
      if (closed) return;        // ефект уже прибрано — потік не відкриваємо
      source = new EventSource(api.streamUrl(runId, seqRef.current));
      source.onmessage = (m) => {
        failures = 0;
        try {
          apply([JSON.parse(m.data) as RunEvent]);
        } catch {
          /* пошкоджений кадр — наступні події однаково донесуть стан */
        }
      };
      source.addEventListener('end', () => {
        closed = true;
        source?.close();
        void finish();
      });
      source.onerror = () => {
        source?.close();
        if (closed) return;
        // Добираємо пропущене запитом і пробуємо під'єднатися знову.
        timer = window.setTimeout(async () => {
          try {
            apply(await api.events(runId, seqRef.current));
            const r = await api.run(runId);
            failures = 0;
            if (r.status !== 'running') {
              closed = true;
              setState((prev) => ({ ...prev, status: r.status, error: r.error }));
              return;
            }
          } catch (e) {
            // 404 означає, що цей процес такого прогону не має: або сервер
            // перезапустили, або прогін давній. Повторювати нема чого.
            if (e instanceof ApiError && e.status === 404) {
              giveUp('this run is unknown to the server: it was started before '
                     + 'the server was restarted. Reload the page.');
              return;
            }
            failures += 1;
            if (failures >= MAX_RETRIES) {
              giveUp(e instanceof ApiError && e.status === 0
                ? 'lost contact with the server after several attempts — check '
                  + 'that it is still running, then reload the page'
                : `the event stream could not be restored: ${String(e)}`);
              return;
            }
          }
          if (!closed) connect();
        }, Math.min(1200 * 2 ** failures, 15000));
      };
    };

    // Спершу — усе, що вже сталося (прогін міг початися до відкриття вкладки).
    void api.events(runId, 0)
      .then(apply)
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) {
          giveUp('this run is unknown to the server: it was started before the '
                 + 'server was restarted. Reload the page.');
        }
      })
      .finally(connect);

    return () => {
      closed = true;
      source?.close();
      if (timer) window.clearTimeout(timer);
    };
  }, [runId, apply]);

  const models = useMemo(
    () => Object.values(state.models).sort((a, b) => a.model.localeCompare(b.model)),
    [state.models]);

  return { ...state, modelList: models };
}
