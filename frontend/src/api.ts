/**
 * The only module that talks to the backend. Types mirror the JSON returned
 * by backend/main.py; if an endpoint changes shape, update it here and the
 * compiler points at every component that needs to follow.
 */

export type Direction = 'lower' | 'higher' | null

export interface SystemInfo {
  name: string
  description: string
  var_names: string[]
  params: Record<string, number>
  true_equations: string[]
}

export interface ModelInfo {
  name: string
  family: string
  config: Record<string, unknown>
  default_selected: boolean
  est_seconds: Record<string, number>
}

export interface MetricInfo {
  key: MetricKey
  label: string
  direction: Direction
  log: boolean
  description: string
}

export interface Options {
  systems: SystemInfo[]
  models: ModelInfo[]
  noise_choices: number[]
  dt_choices: number[]
  n_samples_default: number
  metrics: MetricInfo[]
  pysr_installed: boolean
}

export type MetricKey =
  | 'reconstruction_error' | 'forecast_nrmse' | 'valid_time' | 'n_terms'
  | 'stability' | 'fit_seconds' | 'interpretability' | 'term_f1'

/** A grid: every system x noise level x dt x seed, each fitted by every model. */
export interface ComparisonRequest {
  systems: string[]
  models: string[]
  noises: number[]
  seeds: number
  dts?: number[]
  n_samples?: number
}

export interface StartResponse {
  batch_id: string
  total_runs: number
  eta_seconds: number
  n_datasets: number
}

export interface Run {
  run_id: string
  model_name: string
  family: string
  status: 'ok' | 'failed'
  error: string | null
  system: string
  noise: number
  dt: number
  n_samples: number
  seed: number
  fit_seconds: number | null
  n_terms: number | null
  interpretability: string | null
  reconstruction_error: number | null
  forecast_nrmse: number | null
  valid_time: number | null
  valid_time_frac: number | null
  stability: 'stable' | 'diverged' | 'failed'
  stability_frac: number | null
  term_precision: number | null
  term_recall: number | null
  term_f1: number | null
  coef_error: number | null
  equations: string[] | null
}

export interface ModelSummary {
  model_name: string
  family: string
  n_runs: number
  /** numbers are medians over seeds; stability is "k/n" stable */
  metrics: Record<MetricKey, number | string | null>
}

export interface Comparison {
  batch_id: string
  state: 'running' | 'done' | 'failed' | 'cancelled'
  done: number
  total: number
  elapsed_seconds: number | null
  eta_seconds: number | null
  request: ComparisonRequest | null
  /** 'csv': the user's own data, so no true equations and no truth-based scores */
  source: 'benchmark' | 'csv'
  /** variable names of an uploaded CSV (null for benchmark systems) */
  var_names: string[] | null
  git_commit: string | null
  log_tail: string | null
  runs: Run[]
  summary: {
    /** the per-model summary when the batch has one setting; empty otherwise */
    models: ModelSummary[]
    best: Partial<Record<MetricKey, string[]>>
    n_settings: number
    /** one summary per dataset setting, in registry / ascending order */
    settings: SettingSummary[]
  }
}

export interface SettingSummary {
  system: string
  noise: number
  dt: number
  n_samples: number
  n_seeds: number
  models: ModelSummary[]
  best: Partial<Record<MetricKey, string[]>>
}

/** An HTTP error from the API, with its status code (e.g. 404, 409, 422). */
export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON */ }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<{ ok: boolean; git_commit: string | null }>('/health'),
  options: () => request<Options>('/options'),
  planComparison: (body: ComparisonRequest) =>
    request<Omit<StartResponse, 'batch_id'>>('/comparisons/plan', { method: 'POST', body: JSON.stringify(body) }),
  startComparison: (body: ComparisonRequest) =>
    request<StartResponse>('/comparisons', { method: 'POST', body: JSON.stringify(body) }),
  startCsvComparison: (body: { csv: string; name: string; time_column: string | null; dt: number; models: string[] }) =>
    request<StartResponse>('/comparisons/csv', { method: 'POST', body: JSON.stringify(body) }),
  getComparison: (batchId: string) => request<Comparison>(`/comparisons/${batchId}`),
  cancelComparison: (batchId: string) =>
    request<{ cancelled: boolean }>(`/comparisons/${batchId}`, { method: 'DELETE' }),
}

// ------------------------------------------------------------ run history ---

export interface HistoryFilters {
  batch_id?: string | null
  system?: string[]
  model?: string[]
  status?: 'ok' | 'failed' | null
}

export interface BatchSummary {
  batch_id: string
  started: string
  git_commit: string | null
  n_runs: number
  n_failed: number
  n_stable: number
  systems: string[]
  models: string[]
  noises: number[]
  /** distinct dataset settings (system x noise x dt x samples) in the batch */
  n_settings: number
}

export interface HistoryOverview {
  totals: { runs: number; batches: number; systems: number; models: number; failed: number }
  batches: BatchSummary[]
  facets: { systems: string[]; models: string[]; noises: number[] }
  trend_metrics: TrendMetric[]
}

export interface TrendMetric {
  key: string
  label: string
  direction: Direction
  log: boolean
  description: string
}

export interface RunRow {
  run_id: string
  created_at: string
  batch_id: string
  git_commit: string | null
  system: string
  noise: number
  seed: number
  dt: number
  n_samples: number
  model_name: string
  family: string
  status: 'ok' | 'failed'
  stability: 'stable' | 'diverged' | 'failed'
  reconstruction_error: number | null
  forecast_nrmse: number | null
  valid_time: number | null
  n_terms: number | null
  fit_seconds: number | null
  interpretability: string | null
  term_f1: number | null
  coef_error: number | null
  error: string | null
}

export interface RunDetail {
  run: RunRow & {
    valid_time_frac: number | null
    stability_frac: number | null
    term_precision: number | null
    term_recall: number | null
  }
  equations: string[] | null
  spec: Record<string, unknown>
  features: Record<string, unknown>
  config: Record<string, unknown>
  extra: Record<string, unknown>
}

export interface TrendPanel {
  system: string
  models: string[]
  /** {noise, [model]: value, [model + "__n"]: runs pooled} */
  rows: Array<Record<string, number>>
}

export interface Trend {
  metric: string
  aggregate?: 'median' | 'mean'
  panels: TrendPanel[]
  mixed_sampling: boolean
}

/** ?system=a&system=b&batch_id=x ... (empty values left out) */
export function query(params: Record<string, unknown>): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === '') continue
    if (Array.isArray(v)) v.forEach((x) => q.append(k, String(x)))
    else q.append(k, String(v))
  }
  const s = q.toString()
  return s ? `?${s}` : ''
}

export const historyApi = {
  overview: () => request<HistoryOverview>('/history/overview'),
  runs: (f: HistoryFilters, sort: string, order: 'asc' | 'desc', limit: number, offset: number) =>
    request<{ total: number; runs: RunRow[] }>(`/runs${query({ ...f, sort, order, limit, offset })}`),
  run: (runId: string) => request<RunDetail>(`/runs/${runId}`),
  trend: (metric: string, f: HistoryFilters) => request<Trend>(`/history/trend${query({ metric, ...f })}`),
  csvUrl: (f: HistoryFilters) => `/api/runs.csv${query({ ...f })}`,
}

// --------------------------------------------------------------- explorer ---
// Single fits through pipeline.run_pipeline (backend/explorer.py).

export interface ParamSpec {
  kind: 'int' | 'float'
  default: number
  min: number
  max: number
  step: number
  help: string
}

export interface ExplorerSystem {
  name: string
  description: string
  var_names: string[]
  params: Record<string, number>
  t_end: number
  dt: number
  /** suggested model settings for this system, e.g. {degree: 3} */
  suggested: Record<string, number>
  suggested_model: string
}

export interface ExplorerModel {
  name: string
  description: string
  params: Record<string, ParamSpec>
}

export interface ExplorerOptions {
  systems: ExplorerSystem[]
  models: ExplorerModel[]
  deriv_methods: { key: DerivMethod; label: string; help: string }[]
  limits: { noise: [number, number]; t_end: [number, number]; seed: [number, number] }
  max_csv_chars: number
}

export type DerivMethod = 'finite_difference' | 'smoothed_fd'

export type ExplorerData =
  | { kind: 'demo'; system: string; params: Record<string, number>; noise: number; t_end: number; seed: number }
  | { kind: 'csv'; csv: string; time_column: string | null; dt: number }

export interface FitRequest {
  data: ExplorerData
  model: string
  model_params: Record<string, number>
  scale: boolean
  deriv_method: DerivMethod
  simulate?: boolean
}

export interface FitResult {
  model: string
  params: Record<string, number>
  scaled: boolean
  deriv_method: DerivMethod
  var_names: string[]
  equations: string[]
  /** null for uploaded data (no ground truth) */
  true_equations: string[] | null
  score: number
  /** [variable][library term] */
  coefficients: number[][]
  library: string[]
  n_active: number
  n_samples: number
  n_vars: number
  dt: number
  notes: string[]
  /** false: fitted without the forward simulation (it follows separately) */
  simulated: boolean
  series: {
    stride: number
    t: number[]
    /** one array per variable */
    x: number[][]
    /** null if not simulated or the simulation failed; may be shorter than t */
    x_sim: number[][] | null
  }
}

export interface CsvPeek {
  columns: string[]
  numeric: boolean[]
  n_rows: number
}

export const explorerApi = {
  options: () => request<ExplorerOptions>('/explorer/options'),
  peekCsv: (csv: string) => request<CsvPeek>('/explorer/csv', { method: 'POST', body: JSON.stringify({ csv }) }),
  fit: (body: FitRequest, signal?: AbortSignal) =>
    request<FitResult>('/explorer/fit', { method: 'POST', body: JSON.stringify(body), signal }),
  recommend: (data: ExplorerData) =>
    request<Recommendation>('/explorer/recommend', { method: 'POST', body: JSON.stringify({ data }) }),
}

/** engine/recommend.py: rules-based advice, every item with its reason. */
export interface SuggestionChoice {
  setting: string
  value: unknown
  reason: string
  evidence: Record<string, unknown>
}

export interface MethodPick {
  model: string
  verdict: 'recommended' | 'worth trying' | 'not recommended' | 'not enough data' | 'unavailable'
  points: number
  reasons_for: string[]
  reasons_against: string[]
  config: Record<string, unknown> | null
}

export interface Recommendation {
  summary: string
  picks: MethodPick[]
  suggestion: {
    config: Record<string, unknown>
    choices: SuggestionChoice[]
    warnings: string[]
    diagnostics: Record<string, number | boolean>
  }
  learned: LearnedAdvice
}

/** Out-of-system test scores of one strategy (scripts/train_recommender.py). */
export interface StrategyScores {
  'picks the winner': number
  'picks a contender': number
  'capped extra coef error': number
  'wrong equations': number
}

/** engine/hybrid.py advise(): the trained classifier's view and the hybrid pick. */
export type LearnedAdvice =
  | { available: false; note: string }
  | {
      available: true
      note: string
      probabilities: Record<string, number>  // chance each method wins; PySR is not in the training data
      classifier_pick: string
      confidence: number
      rules_top: string | null
      shortlist: string[]                    // the rules' top 3 the hybrid chooses from
      hybrid_pick: string | null             // null when the rules say there is not enough data
      n_datasets: number | null
      n_systems: number | null
      /** leave-one-system-out scores on the training systems */
      evaluation: LearnedEvaluation | null
      /** the same scores on systems nothing was built on (scripts/validate_holdout.py) */
      holdout: LearnedEvaluation | null
    }

export interface LearnedEvaluation {
  strategies: Record<string, StrategyScores>
  hybrid: string
  // hybrid minus each other strategy, 95% interval from resampling systems
  hybrid_vs: { 'hybrid vs': string; score: string; difference: number; '95% interval': string; 'shown?': string }[]
  n_systems: number
  n_datasets: number
}
