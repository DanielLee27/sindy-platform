import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { api, ApiError, type Comparison, type MetricKey, type Options } from '../api'
import ComparisonTable from '../components/ComparisonTable'
import EquationsPanel from '../components/EquationsPanel'
import ModelCards from '../components/ModelCards'
import ProgressStrip from '../components/ProgressStrip'
import RunBar from '../components/RunBar'
import SystemTiles from '../components/SystemTiles'
import { CHART_METRICS, modelColor } from '../format'

// Recharts is large; load it only once there is a chart to draw.
const MetricChart = lazy(() => import('../components/MetricChart'))

const POLL_MS = 1500
const LAST_BATCH_KEY = 'sindy.lastBatch'

// localStorage is a per-browser convenience (re-show the last result after a
// reload); it can be unavailable, so every access is guarded.
const remember = (id: string) => { try { localStorage.setItem(LAST_BATCH_KEY, id) } catch { /* ignore */ } }
const forget = () => { try { localStorage.removeItem(LAST_BATCH_KEY) } catch { /* ignore */ } }
const recall = () => { try { return localStorage.getItem(LAST_BATCH_KEY) } catch { return null } }

/**
 * Model comparison: choose a benchmark dataset and models, run them through
 * the real engine (via the API), and compare the scores. All numbers shown
 * come from the backend; this component only manages UI state.
 */
export default function ComparisonView({ options, openBatch }: {
  options: Options
  /** batch to show on arrival (e.g. "Open in Compare" from the run history) */
  openBatch?: string | null
}) {
  const [system, setSystem] = useState(options.systems[0]?.name ?? '')
  const [noise, setNoise] = useState(options.noise_choices.includes(0.01) ? 0.01 : options.noise_choices[0])
  const [seeds, setSeeds] = useState(1)
  const [models, setModels] = useState(options.models.filter((m) => m.default_selected).map((m) => m.name))
  const [metric, setMetric] = useState<MetricKey>('reconstruction_error')
  const [plan, setPlan] = useState<{ total_runs: number; eta_seconds: number } | null>(null)

  const [batchId, setBatchId] = useState<string | null>(() => openBatch ?? recall())
  const [job, setJob] = useState<Comparison | null>(null)
  const [error, setError] = useState<string | null>(null)

  const running = job?.state === 'running'

  // Ask the backend what the current settings would run (count + duration).
  useEffect(() => {
    if (!models.length) return
    let stop = false
    api.planComparison({ system, models, noise, seeds })
      .then((p) => { if (!stop) setPlan(p) })
      .catch(() => { if (!stop) setPlan(null) })
    return () => { stop = true }
  }, [system, models, noise, seeds])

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
          setSystem(r.system); setNoise(r.noise); setSeeds(r.seeds)
          setModels(r.models.filter((m) => known.has(m)))  // a model may have been removed since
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
  }, [batchId, options.models])

  const run = useCallback(async () => {
    setError(null)
    try {
      const res = await api.startComparison({ system, models, noise, seeds })
      remember(res.batch_id)
      // Shareable/reloadable URL for this batch, without remounting the view
      // (replaceState does not fire hashchange).
      window.history.replaceState(null, '', `#/compare/${res.batch_id}`)
      setJob(null)
      setBatchId(res.batch_id)
    } catch (e) {
      setError((e as Error).message)
    }
  }, [system, models, noise, seeds])

  const cancel = useCallback(async () => {
    if (!batchId) return
    try { await api.cancelComparison(batchId) } catch (e) { setError((e as Error).message) }
  }, [batchId])

  const toggleModel = (name: string) =>
    setModels((cur) => cur.includes(name) ? cur.filter((m) => m !== name) : [...cur, name])

  // Colour by registry position so a model keeps its colour across batches.
  const colorOf = useMemo(() => {
    const idx = new Map(options.models.map((m, i) => [m.name, i]))
    return (name: string) => modelColor(idx.get(name) ?? options.models.length)
  }, [options.models])

  const summary = job?.summary
  const hasResults = !!summary && summary.models.length > 0
  const resultSystem = options.systems.find((s) => s.name === (job?.request?.system ?? system))
  const metricMeta = options.metrics.find((m) => m.key === metric)!
  const req = job?.request

  return (
    <>
      <SystemTiles systems={options.systems} selected={system} onSelect={setSystem} disabled={running} />

      <RunBar system={system} models={options.models} noiseChoices={options.noise_choices}
        noise={noise} seeds={seeds} selectedModels={models} running={running}
        plan={models.length ? plan : null}
        onNoise={setNoise} onSeeds={setSeeds} onToggleModel={toggleModel} onRun={run} />

      {!options.pysr_installed && (
        <p className="faint note">PySR is not installed in the backend environment (see requirements-pysr.txt).</p>
      )}
      {error && <div className="error-box" style={{ marginBottom: 16 }}>{error}</div>}
      {job && <ProgressStrip job={job} onCancel={cancel} />}

      {!job && !batchId && (
        <section className="card empty">
          Pick a system, a noise level and the models to compare, then press <b>Run comparison</b>.
          <br /><span className="faint">SINDy runs take about a second each; PySR runs take minutes.</span>
        </section>
      )}

      {summary && summary.n_settings > 1 && (
        <section className="card empty">
          This batch covers {summary.n_settings} dataset settings, so it has no single per-model
          summary. Browse it under <a href="#/history">Run history</a>.
        </section>
      )}

      {hasResults && (
        <>
          <div className="results-head">
            <h2>{req?.system ?? resultSystem?.name}</h2>
            {req && (
              <span className="faint">
                noise {+(req.noise * 100).toFixed(2)}% · {req.seeds} seed{req.seeds === 1 ? '' : 's'}
                {req.dt ? ` · dt ${req.dt}` : ''}{req.n_samples ? ` · ${req.n_samples} samples` : ''}
              </span>
            )}
          </div>

          <div className="results-grid">
            <div className="results-main">
              <section className="card card-pad">
                <div className="chart-head">
                  <div className="card-title" style={{ margin: 0 }}>{metricMeta.label}</div>
                  <div className="segmented">
                    {CHART_METRICS.map((k) => (
                      <button key={k} className={k === metric ? 'on' : ''} onClick={() => setMetric(k)}
                        aria-pressed={k === metric}
                        aria-label={options.metrics.find((m) => m.key === k)?.label}
                        title={options.metrics.find((m) => m.key === k)?.description}>
                        {options.metrics.find((m) => m.key === k)?.label}
                      </button>
                    ))}
                  </div>
                </div>
                <p className="faint metric-desc">{metricMeta.description}</p>
                <Suspense fallback={<div className="empty">Loading chart…</div>}>
                  <MetricChart models={summary.models} metric={metric} meta={metricMeta}
                    colorOf={colorOf} best={summary.best[metric] ?? []} />
                </Suspense>
              </section>

              <section className="card">
                <div className="card-title card-pad" style={{ paddingBottom: 0 }}>All score axes</div>
                <ComparisonTable models={summary.models} metrics={options.metrics}
                  best={summary.best} colorOf={colorOf} />
                <p className="faint table-note">
                  Median over seeds. Highlighted = best in the column. “–” = no value
                  (e.g. the forecast diverged, or the model has no named terms). Hover a header for its definition.
                </p>
              </section>
            </div>

            <aside className="results-side">
              <div className="side-title">Models</div>
              <ModelCards models={summary.models} best={summary.best} colorOf={colorOf} />
            </aside>
          </div>

          {resultSystem && (
            <section className="card card-pad" style={{ marginTop: 16 }}>
              <div className="card-title">Recovered equations</div>
              <EquationsPanel system={resultSystem} runs={job!.runs}
                order={summary.models.map((m) => m.model_name)} colorOf={colorOf} />
            </section>
          )}
        </>
      )}
    </>
  )
}
