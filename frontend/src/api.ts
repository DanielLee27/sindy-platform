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
  metrics: MetricInfo[]
  pysr_installed: boolean
}

export type MetricKey =
  | 'reconstruction_error' | 'forecast_nrmse' | 'valid_time' | 'n_terms'
  | 'stability' | 'fit_seconds' | 'interpretability' | 'term_f1'

export interface ComparisonRequest {
  system: string
  models: string[]
  noise: number
  seeds: number
  dt?: number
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
  git_commit: string | null
  log_tail: string | null
  runs: Run[]
  /** n_settings > 1: the batch spans several datasets, so no per-model summary */
  summary: { models: ModelSummary[]; best: Partial<Record<MetricKey, string[]>>; n_settings: number }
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
    throw new Error(detail)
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
  getComparison: (batchId: string) => request<Comparison>(`/comparisons/${batchId}`),
  cancelComparison: (batchId: string) =>
    request<{ cancelled: boolean }>(`/comparisons/${batchId}`, { method: 'DELETE' }),
}
