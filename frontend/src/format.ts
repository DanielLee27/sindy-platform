/** Display formatting only: no scores are computed in the frontend. */
import type { MetricKey, SettingSummary } from './api'

/** Metrics that can be charted (stability and interpretability are categories). */
export const CHART_METRICS: MetricKey[] = [
  'reconstruction_error', 'forecast_nrmse', 'valid_time', 'n_terms', 'fit_seconds', 'term_f1',
]

export function fmtNum(v: number | string | null | undefined, digits = 3): string {
  if (v === null || v === undefined) return '–'
  if (typeof v === 'string') return v
  if (!Number.isFinite(v)) return '–'
  if (v === 0) return '0'
  const a = Math.abs(v)
  if (a >= 1e4 || a < 1e-3) return v.toExponential(digits - 1)
  return Number(v.toPrecision(digits)).toString()
}

export function fmtSeconds(s: number): string {
  if (s < 90) return `${Math.round(s)} s`
  const m = Math.floor(s / 60)
  const r = Math.round(s % 60)
  return r ? `${m} min ${r} s` : `${m} min`
}

export function fmtPct(v: number): string {
  return `${+(v * 100).toFixed(2)}%`
}

/** Fixed colour per model, by position in the engine's registry. Hex (not
 *  CSS variables) because SVG chart attributes need literal colours; keep in
 *  sync with --model-N in index.css. */
const MODEL_COLORS = ['#3987e5', '#e0a83a', '#22b07d', '#d95926', '#8f7cf0', '#d55181', '#2aa3b3']
export function modelColor(index: number): string {
  const n = MODEL_COLORS.length
  return MODEL_COLORS[((index % n) + n) % n]
}

/** "k/n" stable -> tone for a pill */
export function stabilityTone(s: string | number | null): 'good' | 'warn' | 'bad' | '' {
  if (typeof s !== 'string') return ''
  const [k, n] = s.split('/').map(Number)
  if (!n) return ''
  return k === n ? 'good' : k === 0 ? 'bad' : 'warn'
}

/** ISO timestamp (UTC from the store) -> local "12 Nov 2026, 05:45" */
export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return '–'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}

/** "Van der Pol · 1% noise · dt 0.01": only the parts that vary in the batch. */
export function settingLabel(s: SettingSummary, all: SettingSummary[]): string {
  const varies = (k: 'dt' | 'n_samples') => new Set(all.map((x) => x[k])).size > 1
  return [
    s.system,
    `${fmtPct(s.noise)} noise`,
    varies('dt') ? `dt ${s.dt}` : null,
    varies('n_samples') ? `${s.n_samples.toLocaleString()} samples` : null,
  ].filter(Boolean).join(' · ')
}

/** Toggle `v` in a multi-select, never leaving it empty. */
export function toggle<T>(list: T[], v: T): T[] {
  if (!list.includes(v)) return [...list, v]
  return list.length > 1 ? list.filter((x) => x !== v) : list
}
