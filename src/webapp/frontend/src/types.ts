/**
 * Типи відповідей сервера.
 *
 * Дзеркалять `webapp/backend/schemas.py`. Поля навмисно названо так само, як
 * там: перейменування на «гарніші» означало б шар перекладу, у якому
 * заводяться розбіжності, а потім — помилки, які видно лише під час роботи.
 */

export type RunStatus = 'running' | 'ok' | 'failed' | 'cancelled';

/** Типи подій. Значення збігаються з `core.events.Kind`. */
export type EventKind =
  | 'run.started' | 'run.finished' | 'run.failed'
  | 'step.started' | 'step.progress' | 'step.finished'
  | 'step.skipped' | 'step.failed'
  | 'model.fold' | 'model.metrics'
  | 'meta.iteration' | 'meta.metrics'
  | 'artifact' | 'log';

export interface RunEvent {
  kind: EventKind;
  run_id: string;
  step: string | null;
  message: string;
  payload: Record<string, unknown>;
  ts: number;
  seq: number;
}

export interface Step {
  id: string;
  title: string;
  description: string;
  requires: string[];
  produces: string[];
  artifacts: string[];
  group: string;
  optional: boolean;
}

export interface PipelineGroup {
  id: string;
  title: string;
  steps: Step[];
}

export interface Pipeline {
  id: string;
  title: string;
  description: string;
  inputs: string[];
  steps: Step[];
  groups: PipelineGroup[];
  outputs: string[];
}

export interface BaseModelNode {
  id: string;
  title: string;
  representation: string;
  family: string;
  iterative: boolean;
  note: string;
  features: string[];
  n_features: number;
}

export interface FeatureBlock {
  id: string;
  /** Блок п. 2.3.2 записки (1-9). Груп префіксів 11: блоки 1 і 2 записки
   *  складаються з двох груп ознак кожен. */
  thesis_block: number;
  thesis_title: string;
  title: string;
  prefix: string;
  question: string;
  per_model: boolean;
  needs_iterative: boolean;
  features: string[];
  n_features: number;
}

export interface MetaModelNode {
  id: string;
  title: string;
  task: string;
  output: string;
  note: string;
  /** Клас, який фактично навчається, — назва бібліотеки та оцінювача. */
  estimator: string;
  /** Як саме він налаштований. */
  estimator_note: string;
  /** id моделі, яку обгортає конформна надбудова, якщо обгортає. */
  wraps: string | null;
}

export interface Topology {
  base_models: BaseModelNode[];
  ensemble_features: string[];
  blocks: FeatureBlock[];
  meta_models: MetaModelNode[];
  n_features: number;
  trained: boolean;
  arch: string | null;
}

export interface FeatureInfo {
  name: string;
  norm: string | null;
  block: string | null;
  model: string | null;
  quantity: string;
  block_title: string | null;
  block_question: string | null;
  block_number: number | null;
  model_title: string;
  normalisation: string | null;
}

export interface Run {
  run_id: string;
  pipeline: string;
  status: RunStatus;
  error: string | null;
  started_at: number;
  finished_at: number | null;
  elapsed_s: number;
  last_seq: number;
  params: Record<string, unknown>;
}

export interface ColumnRule {
  name: string;
  required: boolean;
  description: string;
  aliases?: string[];
  [k: string]: unknown;
}

export interface DatasetContract {
  columns?: ColumnRule[];
  stages: { id: string; title: string; description: string }[];
  limits: {
    min_rows: number;
    max_rows: number;
    recommended_rows: [number, number];
    max_file_bytes: number;
  };
  [k: string]: unknown;
}

export interface Validation {
  ok: boolean;
  errors: string[];
  warnings: string[];
  detected: Record<string, string | null>;
  stats: Record<string, unknown>;
  conflicts: { smiles: string; names: string[]; labels: number[] }[];
  preview: Record<string, unknown>[];
}

export type DatasetRole = 'train' | 'test';

export interface Dataset {
  name: string;
  source: 'uploaded' | 'reference';
  /** Для прийнятих — вибір користувача; для еталонних — за призначенням. */
  role: DatasetRole;
  /** Чи входить набір у вибірку, на якій навчено поточну модель. */
  pinned: boolean;
  /** Частка сполук, присутніх у навчальних джерелах; null — не міряно. */
  train_overlap: number | null;
  source_file?: string;
  n: number;
  pos_rate: number | null;
  path: string;
  run_id?: string | null;
  warnings: string[];
}

export interface Pin {
  trained_at: string;
  datasets: string[];
  source: string;
  run_id: string;
  arch: string;
  n_meta_examples: number;
  scheme: string;
  metrics: Record<string, number | string>;
}

export interface ModelState {
  trained: boolean;
  instance_model: boolean;
  pinned: Pin | null;
  model: {
    arch?: string;
    n_features?: number;
    n_meta_examples?: number;
    classes?: string[];
  };
  n_history: number;
  reference_datasets: string[];
}

export interface ModelArchive {
  id: string;
  archived_at: string;
  files: string[];
  size_bytes: number;
  arch?: string;
  n_features?: number;
  n_meta_examples?: number;
  pinned?: Pin;
}

export interface Prediction {
  eps_hat: number;
  eps_lo: number;
  eps_hi: number;
  type_pred: string;
  type_proba: Record<string, number>;
  arch: string | null;
}

export interface Result {
  run_id: string;
  dataset: string;
  n: number;
  prediction: Prediction;
  converged: boolean;
  history: Record<string, number>[];
  audit_summary: Record<string, number>;
  n_clusters_flagged: number;
  /** Підсумок кроку `drop_training`; порожній для прогонів до його появи. */
  dedup?: {
    checked?: boolean; n_before?: number;
    n_dropped?: number; n_kept?: number; fraction_dropped?: number;
  };
}

export interface AuditRow {
  cid: string | number;
  smiles: string;
  label: number;
  s_noisy: number;
  tier: string | null;
  rank: number | null;
  reasons: string;
  suggested_label: number | null;
  label_flip: boolean | null;
  cluster: number | null;
  in_suspicious_cluster: boolean | null;
  cluster_motif: string | null;
  ens_mean_prob: number | null;
}

export interface Cluster {
  cluster: number;
  size: number;
  s_mean: number | null;
  p_value: number | null;
  p_adj: number | null;
  significant: boolean | null;
  enrichment: number | null;
  mcs_smarts: string | null;
  pains_alert: string | null;
}

export interface Health {
  ok: boolean;
  profile: string;
  meta_model: boolean;
  instance_model: boolean;
  n_uploaded_datasets: number;
  n_reference_datasets: number;
  layers: Record<string, string>;
  versions: Record<string, string>;
}


// ------------------------------------------------------------ методика

export interface MethodologyInfo {
  profile: string;
  data: {
    base_datasets: string[];
    n_scaffold_folds?: number | null;
    max_n?: number | null;
    ecfp?: Record<string, unknown>;
  };
  noise: {
    levels: number[];
    types: string[];
    repeats: number;
    combinations_per_dataset: number;
    struct: Record<string, unknown>;
    asym: Record<string, unknown>;
    idn: Record<string, unknown>;
  };
  ensemble: {
    n_folds?: number | null;
    models: {
      id: string; title: string; representation: string;
      family: string; iterative: boolean; note: string;
    }[];
  };
  features: {
    n_features?: number | null;
    thesis_blocks: {
      number: number;
      title: string;
      groups: {
        id: string; title: string; prefix: string;
        question: string; per_model: boolean;
      }[];
    }[];
  };
  upper_level: {
    candidates: {
      id: string; title: string; task: string; output: string; note: string;
    }[];
    chosen?: string | null;
    alpha_lo?: number | null;
    alpha_hi?: number | null;
  };
  diagnosis: {
    two_stage: Record<string, number | string | undefined>;
    permutations?: number | null;
    fdr_q?: number | null;
    struct_threshold?: number | null;
  };
  pipelines: Pipeline[];
  /** Фактичні розбиття останнього навчання, а не опис схеми. */
  validation: {
    scheme: string;
    schemes: string[];
    max_overlap: number;
    n_excluded_total?: number;
    splits: {
      name: string; n_train: number; n_test: number; excluded: string[];
    }[];
  } | null;
  training_overlap: {
    training_roots: string[];
    n_training_compounds: number;
    datasets: Record<string, {
      n: number; n_in_training: number;
      fraction: number; is_training_source: boolean;
    }>;
  } | null;
  pinned: Pin | null;
  last_evaluation: {
    source: string;
    rows: Record<string, unknown>[];
  } | null;
  targets: {
    source: string;
    arch?: string;
    scheme?: string;
    targets: Record<string, {
      target?: unknown; value?: unknown;
      /** Поле зветься саме `met`: так його пише конвеєр. */
      met?: boolean; op?: string;
    }>;
  } | null;
}


/**
 * Дані одного рисунка. Форма залежить від виду графіка, тому поля вільні:
 * кожен компонент читає ті, які сам поклав у відповідь свого будівника.
 */
export interface FigureData {
  id: string;
  title: string;
  source: string;
  available: boolean;
  reason?: string;
  kind?: string;
  [key: string]: unknown;
}

export interface FigureInfo {
  id: string;
  title: string;
  source: string;
  available: boolean;
}
