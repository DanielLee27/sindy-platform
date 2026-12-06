import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { api, ApiError, historyApi, type Comparison, type MetricKey, type Options, type Trend } from '../api'
import ComparisonTable from '../components/ComparisonTable'
import EquationsPanel from '../components/EquationsPanel'
import ModelCards from '../components/ModelCards'
import OwnData, { type OwnCsv } from '../components/OwnData'
import ProgressStrip from '../components/ProgressStrip'
import RunBar from '../components/RunBar'
import SettingsTable from '../components/SettingsTable'
import SystemTiles from '../components/SystemTiles'
import { CHART_METRICS, modelColor, settingLabel, toggle } from '../format'

// Recharts is large; load it only once there is a chart to draw.
const MetricChart = lazy(() => import('../components/MetricChart'))
const TrendChart = lazy(() => import('../components/history/TrendChart'))

const POLL_MS = 1500
// Scores that need the true equations: blank for an uploaded CSV.
const TRUTH_METRICS: MetricKey[] = ['reconstruction_error', 'term_f1']
const LAST_BATCH_KEY = 'sindy.lastBatch'

// localStorage is a per-browser convenience (re-show the last result after a
// reload); it can be unavailable, so every access is guarded.
const remember = (id: string) => { try { localStorage.setItem(LAST_BATCH_KEY, id) } catch { /* ignore */ } }
const forget = () => { try { localStorage.removeItem(LAST_BATCH_KEY) } catch { /* ignore */ } }
const recall = () => { try { return localStorage.getItem(LAST_BATCH_KEY) } catch { return null } }

/**
 * Model comparison: choose a grid of benchmark datasets (systems x noise
 * levels x sampling) or one CSV of your own, and models; run them through
 * the real engine (via the API), and compare the scores, per dataset and
 * across the grid. All numbers shown come from the backend; this component
 * only manages UI state.
 */
export default function ComparisonView({ options, openBatch }: {
  options: Options
  /** batch to show on arrival (e.g. "Open in Compare" from the run history) */
  openBatch?: string | null
}) {
  const [systems, setSystems] = useState([options.systems[0]?.name ?? ''])
  const [noises, setNoises] = useState([options.noise_choices.includes(0.01) ? 0.01 : options.noise_choices[0]])
  const [seeds, setSeeds] = useState(1)
  const [dts, setDts] = useState([options.dt_choices.includes(0.01) ? 0.01 : options.dt_choices[0]])
  const [nSamples, setNSamples] = useState(options.n_samples_default)
  const [models, setModels] = useState(options.models.filter((m) => m.default_selected).map((m) => m.name))
  const [pickedMetric, setMetric] = useState<MetricKey>('reconstruction_error')
  const [own, setOwn] = useState<OwnCsv | null>(null)   // an uploaded CSV, instead of the grid
  const [plan, setPlan] = useState<{ n_datasets: number; total_runs: number; eta_seconds: number } | null>(null)

  const [batchId, setBatchId] = useState<string | null>(() => openBatch ?? recall())
  const [job, setJob] = useState<Comparison | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState(0)   // which dataset setting is shown in full
  const [trend, setTrend] = useState<Trend | null>(null)

  const running = job?.state === 'running'
  const isCsv = job?.source === 'csv'
  const metric = isCsv && TRUTH_METRICS.includes(pickedMetric) ? 'forecast_nrmse' : pickedMetric
  const request = useMemo(() => ({ systems, models, noises, seeds, dts, n_samples: nSamples }),
    [systems, models, noises, seeds, dts, nSamples])

  // Ask the backend what the current settings would run (count + duration).
  useEffect(() => {
    if (!models.length || own) return
    let stop = false
    api.planComparison(request)
      .then((p) => { if (!stop) setPlan(p) })
      .catch(() => { if (!stop) setPlan(null) })
    return () => { stop = true }
  }, [request, models.length, own])
  // One CSV = one dataset; the slowest benchmark estimate stands in for its size.
  const ownPlan = own && {
    n_datasets: 1, total_runs: models.length,
    eta_seconds: options.models.filter((m) => models.includes(m.name))
      .reduce((sum, m) => sum + Math.max(0, ...Object.values(m.est_seconds)), 0),
  }

  // Poll the job while it runs; fetch once otherwise (e.g. after a reload).
  useEffect(() => {
    if (!batchId) return
    let stop = false
    let first = true
    let timer: number | undefined
    const tick = async () => {
      try {
        const j = await api.getComparison(batchId)
        if (stop) return
        setJob(j)
        // Show the batch's own settings in the form (matters after a reload).
        const r = j.request
        if (first && r) {
          const known = new Set(options.models.map((m) => m.name))
          if (j.source !== 'csv') {   // a CSV batch has no grid to show in the form
            const knownSys = new Set(options.systems.map((s) => s.name))
            const sys = r.systems.filter((s) => knownSys.has(s))
            if (sys.length) setSystems(sys)
            setNoises(r.noises); setSeeds(r.seeds)
            if (r.dts?.length) setDts(r.dts)
            if (r.n_samples) setNSamples(r.n_samples)
          }
          const ms = r.models.filter((m) => known.has(m))  // a model may have been removed since
          if (ms.length) setModels(ms)
        }
        first = false
        if (j.state === 'running') timer = window.setTimeout(tick, POLL_MS)
      } catch (e) {
        if (stop) return
        // A remembered batch that no longer exists is not an error worth showing.
        if (e instanceof ApiError && e.status === 404) { forget(); setBatchId(null); setJob(null) }
        else setError(`Lost contact with the engine: ${(e as Error).message}`)
      }
    }
    tick()
    return () => { stop = true; window.clearTimeout(timer) }
  }, [batchId, options.models, options.systems])

  const summary = job?.summary
  const settings = useMemo(() => summary?.settings ?? [], [summary])
  const nNoises = new Set(settings.map((s) => s.noise)).size

  // Score vs noise across the grid: the run-history trend, for this batch.
  useEffect(() => {
    if (!batchId || nNoises < 2) return
    let stop = false
    historyApi.trend(metric, { batch_id: batchId })
      .then((t) => { if (!stop) setTrend(t) })
      .catch(() => { if (!stop) setTrend(null) })
    return () => { stop = true }
  }, [batchId, metric, nNoises, job?.done])

  const run = useCallback(async () => {
    setError(null)
    try {
      const res = own
        ? await api.startCsvComparison({ csv: own.text, name: own.name.replace(/\.csv$/i, '').slice(0, 60) || 'your data',
            time_column: own.timeCol, dt: own.dt, models })
        : await api.startComparison(request)
      remember(res.batch_id)
      // Shareable/reloadable URL for this batch, without remounting the view
      // (replaceState does not fire hashchange).
      window.history.replaceState(null, '', `#/compare/${res.batch_id}`)
      setJob(null); setTrend(null); setSelected(0)
      setBatchId(res.batch_id)
    } catch (e) {
      setError((e as Error).message)
    }
  }, [request, own, models])

  const cancel = useCallback(async () => {
    if (!batchId) return
    try { await api.cancelComparison(batchId) } catch (e) { setError((e as Error).message) }
  }, [batchId])

  // Colour by registry position so a model keeps its colour across batches.
  const colorOf = useMemo(() => {
    const idx = new Map(options.models.map((m, i) => [m.name, i]))
    return (name: string) => modelColor(idx.get(name) ?? options.models.length)
  }, [options.models])

  const cur = settings[Math.min(selected, settings.length - 1)]
  const curSystem = cur && (options.systems.find((s) => s.name === cur.system)
    // an uploaded CSV: no description and no true equations
    ?? (isCsv ? { name: cur.system, description: '', var_names: job?.var_names ?? [], params: {}, true_equations: [] } : undefined))
  const curRuns = useMemo(() => (job?.runs ?? []).filter((r) => cur && r.system === cur.system
    && r.noise === cur.noise && r.dt === cur.dt && r.n_samples === cur.n_samples), [job?.runs, cur])
  const gridModels = useMemo(() => {
    const names = new Set(settings.flatMap((s) => s.models.map((m) => m.model_name)))
    return [...options.models.map((m) => m.name).filter((n) => names.has(n)),
      ...[...names].filter((n) => !options.models.some((m) => m.name === n)).sort()]
  }, [settings, options.models])
  const failedRuns = (job?.runs ?? []).filter((r) => r.status !== 'ok')
  const metricMeta = options.metrics.find((m) => m.key === metric)!
  const isGrid = settings.length > 1

  const metricPicker = (
    <div className="segmented">
      {CHART_METRICS.filter((k) => !isCsv || !TRUTH_METRICS.includes(k)).map((k) => {
        const m = options.metrics.find((x) => x.key === k)
        return (
          <button key={k} className={k === metric ? 'on' : ''} onClick={() => setMetric(k)}
            aria-pressed={k === metric} aria-label={m?.label} title={m?.description}>
            {m?.label}
          </button>
        )
      })}
    </div>
  )

  return (
    <>
      <SystemTiles systems={options.systems} selected={own ? [] : systems} disabled={running || !!own}
        onToggle={(name) => setSystems((cur) => toggle(cur, name))} />
      <OwnData value={own} onChange={setOwn} disabled={running} />

      <RunBar systems={systems} models={options.models} noiseChoices={options.noise_choices}
        dtChoices={options.dt_choices} noises={noises} seeds={seeds} dts={dts} nSamples={nSamples}
        selectedModels={models} running={running} ownData={!!own}
        plan={models.length ? (ownPlan || plan) : null}
        onNoises={setNoises} onSeeds={setSeeds} onDts={setDts} onSamples={setNSamples}
        onToggleModel={(name) => setModels((cur) => cur.includes(name) ? cur.filter((m) => m !== name) : [...cur, name])}
        onRun={run} />

      {!options.pysr_installed && (
        <p className="faint note">PySR is not installed in the backend environment (see requirements-pysr.txt).</p>
      )}
      {error && <div className="error-box" style={{ marginBottom: 16 }}>{error}</div>}
      {job && <ProgressStrip job={job} onCancel={cancel} />}
      {job && job.runs.length > 0 && (
        <div className="batch-actions">
          {failedRuns.length > 0 && (
            <details className="disclosure failed-runs">
              <summary className="bad-text">{failedRuns.length} failed run{failedRuns.length === 1 ? '' : 's'}</summary>
              <div className="table-wrap">
                <table className="table">
                  <thead><tr><th>Dataset</th><th className="num">Seed</th><th>Model</th><th>Error</th></tr></thead>
                  <tbody>
                    {failedRuns.map((r) => (
                      <tr key={r.run_id}>
                        <td>{r.system} · {+(r.noise * 100).toFixed(2)}% noise</td>
                        <td className="num mono">{r.seed}</td>
                        <td>{r.model_name}</td>
                        <td className="mono bad-text">{r.error ?? 'failed'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
          <a className="btn btn-small" href={historyApi.csvUrl({ batch_id: job.batch_id })}
            download={`comparison_${job.batch_id}.csv`}>Download these runs (CSV)</a>
        </div>
      )}

      {!job && !batchId && (
        <section className="card empty">
          Pick one or more systems and noise levels (or a CSV of your own), the models to compare, then press <b>Run comparison</b>.
          <br /><span className="faint">SINDy runs take about a second each; PySR runs take minutes.</span>
        </section>
      )}

      {isGrid && (
        <section className="card card-pad" style={{ marginBottom: 16 }}>
          <div className="chart-head">
            <div className="card-title" style={{ margin: 0 }}>
              All {settings.length} datasets <span className="faint card-sub">{metricMeta.label}</span>
            </div>
            {metricPicker}
          </div>
          <p className="faint metric-desc">{metricMeta.description}</p>
          {nNoises > 1 && trend && (
            <Suspense fallback={<div className="empty">Loading chart…</div>}>
              <TrendChart trend={trend} meta={metricMeta} colorOf={colorOf} />
            </Suspense>
          )}
          <SettingsTable settings={settings} metric={metric} meta={metricMeta} models={gridModels}
            colorOf={colorOf} selected={Math.min(selected, settings.length - 1)} onSelect={setSelected} />
        </section>
      )}

      {cur && cur.models.length > 0 && (
        <>
          <div className="results-head">
            <h2>{cur.system}</h2>
            <span className="faint">
              {isCsv ? 'your data · estimated noise' : 'noise'} {+(cur.noise * 100).toFixed(2)}% · {cur.n_seeds} seed{cur.n_seeds === 1 ? '' : 's'}
              {` · dt ${cur.dt} · ${cur.n_samples.toLocaleString()} samples`}
            </span>
            {isGrid && (
              <select className="select select-compact results-pick" value={Math.min(selected, settings.length - 1)}
                aria-label="Dataset shown" onChange={(e) => setSelected(Number(e.target.value))}>
                {settings.map((s, i) => <option key={i} value={i}>{settingLabel(s, settings)}</option>)}
              </select>
            )}
          </div>

          <div className="results-grid">
            <div className="results-main">
              <section className="card card-pad">
                <div className="chart-head">
                  <div className="card-title" style={{ margin: 0 }}>{metricMeta.label}</div>
                  {!isGrid && metricPicker}
                </div>
                {!isGrid && <p className="faint metric-desc">{metricMeta.description}</p>}
                <Suspense fallback={<div className="empty">Loading chart…</div>}>
                  <MetricChart models={cur.models} metric={metric} meta={metricMeta}
                    colorOf={colorOf} best={cur.best[metric] ?? []} />
                </Suspense>
              </section>

              <section className="card">
                <div className="card-title card-pad" style={{ paddingBottom: 0 }}>All score axes</div>
                <ComparisonTable models={cur.models} metrics={options.metrics}
                  best={cur.best} colorOf={colorOf} />
                <p className="faint table-note">
                  Median over seeds. Highlighted = best in the column. “–” = no value
                  (e.g. the forecast diverged, or the model has no named terms). Hover a header for its definition.
                  {isCsv && ' Your data has no known true equations, so reconstruction error and term F1 are blank; forecasts are scored against the last 20% of the file.'}
                </p>
              </section>
            </div>

            <aside className="results-side">
              <div className="side-title">Models</div>
              <ModelCards models={cur.models} best={cur.best} colorOf={colorOf}
                headline={isCsv ? 'forecast_nrmse' : 'reconstruction_error'} />
            </aside>
          </div>

          {curSystem && (
            <section className="card card-pad" style={{ marginTop: 16 }}>
              <div className="card-title">Recovered equations</div>
              <EquationsPanel system={curSystem} runs={curRuns}
                order={cur.models.map((m) => m.model_name)} colorOf={colorOf} />
            </section>
          )}
        </>
      )}
    </>
  )
}
