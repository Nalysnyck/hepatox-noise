/**
 * Клієнт API.
 *
 * Одне місце, де відомі адреси й де обробляються помилки. Сервер на відмову
 * віддає `{detail: "..."}`; тут це перетворюється на виняток із тим самим
 * текстом, тому повідомлення, яке бачить користувач, — те саме, що написав
 * бекенд, а не вигадане інтерфейсом.
 */
import type {
  AuditRow, Cluster, Dataset, DatasetContract, FeatureInfo, Health,
  FigureData, FigureInfo,
  MethodologyInfo, ModelArchive, ModelState, Pipeline, Result, Run,
  RunEvent, Topology,
  Validation,
} from './types';

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = 'ApiError';
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError('the server is unreachable — check that it is running', 0);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === 'string') detail = body.detail;
      else if (Array.isArray(body.detail)) detail = JSON.stringify(body.detail);
    } catch {
      /* тіло не JSON — лишаємо код стану */
    }
    throw new ApiError(detail, res.status);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | boolean | undefined>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== '') p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : '';
}

export const api = {
  health: () => request<Health>('/health'),

  // --------------------------------------------------------- архітектура
  pipelines: () => request<Pipeline[]>('/pipelines'),
  pipeline: (id: string) => request<Pipeline>(`/pipelines/${id}`),
  topology: () => request<Topology>('/topology'),

  // ------------------------------------------------------------- рисунки
  figures: () => request<FigureInfo[]>('/figures'),
  figure: (id: string) => request<FigureData>(`/figures/${id}`),
  feature: (name: string) =>
    request<FeatureInfo>(`/topology/feature/${encodeURIComponent(name)}`),

  // ---------------------------------------------------------- набори
  contract: () => request<DatasetContract>('/dataset-contract'),
  datasets: () => request<Dataset[]>('/datasets'),
  deleteDataset: (name: string) =>
    request<{ deleted: string }>(`/datasets/${encodeURIComponent(name)}`,
      { method: 'DELETE' }),

  validate: (file: File, cols: Partial<Record<'smiles_col' | 'label_col' | 'id_col', string>> = {}) => {
    const fd = new FormData();
    fd.append('file', file);
    for (const [k, v] of Object.entries(cols)) if (v) fd.append(k, v);
    return request<Validation>('/datasets/validate', { method: 'POST', body: fd });
  },

  upload: (file: File, name: string, role: 'train' | 'test',
           cols: Partial<Record<'smiles_col' | 'label_col' | 'id_col', string>> = {}) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('name', name);
    fd.append('role', role);
    for (const [k, v] of Object.entries(cols)) if (v) fd.append(k, v);
    return request<Run>('/datasets', { method: 'POST', body: fd });
  },

  // ----------------------------------------------------- стан моделі
  model: () => request<ModelState>('/model'),
  methodology: () => request<MethodologyInfo>('/methodology'),
  modelHistory: () => request<ModelArchive[]>('/model/history'),
  resetModel: () =>
    request<{ archived: boolean; id?: string }>('/model/reset', { method: 'POST' }),
  restoreModel: (id: string) =>
    request<{ restored: string }>(`/model/restore/${encodeURIComponent(id)}`,
      { method: 'POST' }),
  trainReference: () =>
    request<Run>('/model/train-reference', { method: 'POST' }),
  evaluateReference: () =>
    request<Run>('/model/evaluate-reference', { method: 'POST' }),

  // ---------------------------------------------------------- прогони
  startRun: (pipeline: string, params: Record<string, unknown> = {},
             only?: string[]) =>
    request<Run>('/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pipeline, params, only: only ?? null }),
    }),
  runs: () => request<Run[]>('/runs'),
  runHistory: (limit = 50) => request<Record<string, unknown>[]>(`/runs/history${qs({ limit })}`),
  run: (id: string) => request<Run>(`/runs/${id}`),
  events: (id: string, since = 0) => request<RunEvent[]>(`/runs/${id}/events${qs({ since })}`),
  cancel: (id: string) => request<{ run_id: string }>(`/runs/${id}/cancel`, { method: 'POST' }),

  // --------------------------------------------------------- результати
  results: () => request<Result[]>('/results'),
  result: (id: string) => request<Result>(`/results/${id}`),
  audit: (id: string, o: { limit?: number; offset?: number; tier?: string;
                           only_flagged?: boolean } = {}) =>
    request<AuditRow[]>(`/results/${id}/audit${qs(o)}`),
  clusters: (id: string, onlySignificant = true) =>
    request<Cluster[]>(`/results/${id}/clusters${qs({ only_significant: onlySignificant })}`),
  clusterMembers: (id: string, cluster: number, limit = 100) =>
    request<AuditRow[]>(`/results/${id}/clusters/${cluster}/members${qs({ limit })}`),

  auditCsvUrl: (id: string) => `/api/results/${id}/audit.csv`,
  moleculeUrl: (smiles: string) => `/api/molecule.svg${qs({ smiles })}`,
  /** Потік подій прогону. Повертає функцію від'єднання. */
  streamUrl: (id: string, since = 0) => `/api/runs/${id}/stream${qs({ since })}`,
};
