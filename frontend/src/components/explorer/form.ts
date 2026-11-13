/**
 * Explorer form state and the rules for turning it into a fit request.
 * Defaults come from the pipeline registries via /api/explorer/options.
 */
import type { CsvPeek, DerivMethod, ExplorerOptions, ExplorerSystem, FitRequest } from '../../api'
import { parseNum, toText } from './fields'

export interface ExplorerForm {
  source: 'demo' | 'csv'
  system: string
  sysParams: Record<string, string>
  noise: string
  tEnd: string
  seed: string
  csvName: string | null
  csvText: string | null
  peek: CsvPeek | null
  timeCol: string | null
  dt: string
  scale: boolean
  deriv: DerivMethod
  model: string
  modelParams: Record<string, string>
}

/** The model's defaults, overridden by what the demo system suggests (e.g.
 *  degree 3 for Van der Pol), as on the Streamlit page. */
export function modelDefaults(opts: ExplorerOptions, model: string, system?: ExplorerSystem) {
  const spec = opts.models.find((m) => m.name === model)
  if (!spec) return {}
  const out: Record<string, number> = {}
  for (const [k, p] of Object.entries(spec.params)) out[k] = system?.suggested[k] ?? p.default
  return toText(out)
}

function systemPart(opts: ExplorerOptions, s: ExplorerSystem) {
  const model = opts.models.some((m) => m.name === s.suggested_model) ? s.suggested_model : opts.models[0].name
  return {
    system: s.name, sysParams: toText(s.params), tEnd: String(s.t_end),
    model, modelParams: modelDefaults(opts, model, s),
  }
}

export function initialForm(opts: ExplorerOptions, systemName?: string): ExplorerForm {
  const s = opts.systems.find((x) => x.name === systemName) ?? opts.systems[0]
  return {
    source: 'demo', noise: '0', seed: '0',
    csvName: null, csvText: null, peek: null, timeCol: null, dt: '0.01',
    scale: false, deriv: 'finite_difference',
    ...systemPart(opts, s),
  }
}

/** Switching systems resets parameters, duration and model settings to that
 *  system's defaults (they are tuned per system). */
export function withSystem(opts: ExplorerOptions, f: ExplorerForm, name: string): ExplorerForm {
  const s = opts.systems.find((x) => x.name === name)
  return s ? { ...f, ...systemPart(opts, s) } : f
}

export function withModel(opts: ExplorerOptions, f: ExplorerForm, model: string): ExplorerForm {
  const s = f.source === 'demo' ? opts.systems.find((x) => x.name === f.system) : undefined
  return { ...f, model, modelParams: modelDefaults(opts, model, s) }
}

/** A guess at the time column of an uploaded CSV. */
export function guessTimeColumn(columns: string[]): string | null {
  return columns.find((c) => ['t', 'time', 'times', 'timestamp'].includes(c.trim().toLowerCase())) ?? null
}

/** Form -> request, or the list of what still needs fixing. */
export function buildRequest(opts: ExplorerOptions, f: ExplorerForm): { req: FitRequest | null; errors: string[] } {
  const errors: string[] = []
  const num = (label: string, text: string, range: Parameters<typeof parseNum>[1]) => {
    const { value, error } = parseNum(text, range)
    if (error) errors.push(`${label}: ${error}`)
    return value ?? 0
  }

  let data: FitRequest['data']
  if (f.source === 'demo') {
    const params: Record<string, number> = {}
    for (const [k, v] of Object.entries(f.sysParams)) params[k] = num(k, v, {})
    const [nlo, nhi] = opts.limits.noise
    const [tlo, thi] = opts.limits.t_end
    const [slo, shi] = opts.limits.seed
    data = {
      kind: 'demo', system: f.system, params,
      noise: num('Noise', f.noise, { min: nlo, max: nhi }),
      t_end: num('Duration', f.tEnd, { min: tlo, max: thi }),
      seed: num('Seed', f.seed, { min: slo, max: shi, int: true }),
    }
  } else {
    if (!f.csvText) errors.push('Choose a CSV file')
    data = {
      kind: 'csv', csv: f.csvText ?? '', time_column: f.timeCol,
      dt: f.timeCol ? 0.01 : num('dt', f.dt, { min: 0, exclusiveMin: true }),
    }
  }

  const spec = opts.models.find((m) => m.name === f.model)
  const model_params: Record<string, number> = {}
  for (const [k, p] of Object.entries(spec?.params ?? {})) {
    model_params[k] = num(k, f.modelParams[k] ?? '', { min: p.min, max: p.max, int: p.kind === 'int' })
  }

  if (errors.length) return { req: null, errors }
  return { req: { data, model: f.model, model_params, scale: f.scale, deriv_method: f.deriv }, errors }
}

/** Identifies a request's inputs, to tell when results are out of date. */
export function requestKey(req: FitRequest | null): string | null {
  if (!req) return null
  // An uploaded CSV can be megabytes: fingerprint it instead of copying it.
  const data = req.data.kind === 'csv'
    ? { ...req.data, csv: `${req.data.csv.length}:${req.data.csv.slice(0, 256)}:${req.data.csv.slice(-256)}` }
    : req.data
  return JSON.stringify({ ...req, data, simulate: undefined })
}
