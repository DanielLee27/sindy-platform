import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { explorerApi, type ExplorerOptions, type FitResult } from '../api'
import AdvicePanel from '../components/explorer/AdvicePanel'
import CoefficientTable from '../components/explorer/CoefficientTable'
import ExplorerSettings from '../components/explorer/ExplorerSettings'
import type { PlotKind } from '../components/explorer/ExplorerPlots'
import { buildRequest, initialForm, requestKey, type ExplorerForm } from '../components/explorer/form'
import { fmtNum } from '../format'

// Recharts is large; load it only once there is something to plot.
const ExplorerPlots = lazy(() => import('../components/explorer/ExplorerPlots'))

const PLOTS: Array<{ key: PlotKind; label: string; description: string }> = [
  { key: 'phase', label: 'Phase portrait', description: 'Every pair of variables plotted against each other.' },
  { key: 'trajectories', label: 'Trajectories', description: 'Each variable over time.' },
  { key: 'recovered', label: 'Recovered vs data', description: 'The data next to a forward simulation of the recovered equations.' },
]

/**
 * Explorer: fit ONE model to one dataset (a demo system or an uploaded CSV)
 * and inspect it: equations next to the truth, score, coefficients, plots.
 * The fit is pipeline.run_pipeline behind POST /api/explorer/fit.
 */
export default function ExplorerView() {
  const [opts, setOpts] = useState<ExplorerOptions | null>(null)
  const [form, setForm] = useState<ExplorerForm | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    explorerApi.options()
      .then((o) => { setOpts(o); setForm(initialForm(o)) })
      .catch((e: Error) => setLoadError(e.message))
  }, [])

  if (loadError) return <div className="error-box">Could not load the Explorer settings: {loadError}</div>
  if (!opts || !form) return <div className="card empty">Loading systems and models…</div>
  return <Explorer opts={opts} form={form} setForm={setForm} />
}

function Explorer({ opts, form, setForm }: {
  opts: ExplorerOptions
  form: ExplorerForm
  setForm: (f: ExplorerForm) => void
}) {
  const [result, setResult] = useState<FitResult | null>(null)
  const [resultKey, setResultKey] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [simPending, setSimPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [plot, setPlot] = useState<PlotKind>('phase')
  const latest = useRef(0)      // ignore answers to superseded fits
  const simAbort = useRef<AbortController | null>(null)

  const { req, errors } = useMemo(() => buildRequest(opts, form), [opts, form])
  const key = useMemo(() => requestKey(req), [req])
  // advice depends on the data only, not on the model settings
  const dataKey = useMemo(() => (req ? requestKey({ ...req, model: '', model_params: {}, scale: false, deriv_method: 'finite_difference' }) : null), [req])

  useEffect(() => () => simAbort.current?.abort(), [])

  const fit = async () => {
    if (!req) return
    const id = ++latest.current
    simAbort.current?.abort()
    const abort = new AbortController()
    simAbort.current = abort
    setBusy(true); setError(null)

    // Two requests: without the simulation (milliseconds) to show the
    // equations at once, and with it (seconds for chaotic systems) for the
    // trajectory plot. The fit is deterministic, so both agree.
    const withSim = explorerApi.fit({ ...req, simulate: true }, abort.signal)
    withSim.catch(() => { /* handled below */ })
    try {
      const quick = await explorerApi.fit({ ...req, simulate: false })
      if (id !== latest.current) return
      setResult(quick); setResultKey(key); setSimPending(true)
    } catch (e) {
      if (id === latest.current) { setError((e as Error).message); setBusy(false) }
      abort.abort()
      return
    }
    setBusy(false)
    try {
      const full = await withSim
      if (id === latest.current) setResult(full)
    } catch (e) {
      if (id === latest.current && (e as Error).name !== 'AbortError') {
        setResult((r) => r && { ...r, notes: [...r.notes, `Simulation request failed: ${(e as Error).message}`], simulated: true })
      }
    } finally {
      if (id === latest.current) setSimPending(false)
    }
  }

  const stale = result && resultKey !== key
  const names = result?.var_names ?? []
  const coefCount = result ? result.coefficients.length * result.library.length : 0

  return (
    <div className="explorer-grid">
      <ExplorerSettings opts={opts} form={form} setForm={setForm} busy={busy}
        canFit={!!req} errors={errors} onFit={fit} />

      <div className="results-main">
        {error && <div className="error-box">{error}</div>}

        {!result && !error && (
          <section className="card empty">
            {form.source === 'demo'
              ? <>Choose a system and model settings, then press <b>Fit model</b>.</>
              : form.peek
                ? <>Data ready: {form.peek.n_rows.toLocaleString()} rows. Press <b>Fit model</b>.</>
                : <>Upload a CSV with one column per variable (and optionally a time column).</>}
            <br /><span className="faint">A fit takes well under a second; simulating the result can take a few more.</span>
          </section>
        )}

        {result && (
          <>
            {stale && (
              <div className="banner warn" role="status">
                Settings changed since this fit. Press <b>Fit model</b> to update.
              </div>
            )}
            {result.notes.map((n) => <div key={n} className="banner warn">{n}</div>)}

            <section className="card card-pad">
              <div className="card-title">Recovered equations <span className="faint card-sub">{result.model}</span></div>
              <div className="eq-grid">
                <div className="eq-card">
                  <div className="eq-title">SINDy</div>
                  <pre className="mono">{result.equations.map((e, i) => `d${names[i]}/dt = ${e || '0'}`).join('\n')}</pre>
                </div>
                {result.true_equations && (
                  <div className="eq-card truth">
                    <div className="eq-title">True system</div>
                    <pre className="mono">{result.true_equations.map((e, i) => `d${names[i]}/dt = ${e}`).join('\n')}</pre>
                  </div>
                )}
              </div>
              {result.scaled && result.true_equations && (
                <p className="faint table-note" style={{ padding: '10px 0 0' }}>
                  The recovered equations are in z-scored variables; the true system is in original units.
                </p>
              )}
            </section>

            <div className="tiles stat-tiles explorer-stats">
              <Stat label="R² (derivative fit)" value={result.score.toFixed(4)}
                hint="how well the equations predict the estimated dx/dt" />
              <Stat label="Active terms" value={`${result.n_active} / ${coefCount}`}
                hint="nonzero coefficients; fewer is sparser" />
              <Stat label="Library size" value={String(result.library.length)} hint="candidate terms per equation" />
              <Stat label="Samples" value={result.n_samples.toLocaleString()}
                hint={`${result.n_vars} variables · dt ${fmtNum(result.dt, 3)}`} />
            </div>

            <section className="card card-pad">
              <div className="chart-head">
                <div className="card-title" style={{ margin: 0 }}>Plots</div>
                <div className="segmented">
                  {PLOTS.map((p) => (
                    <button key={p.key} className={p.key === plot ? 'on' : ''} aria-pressed={p.key === plot}
                      onClick={() => setPlot(p.key)}>
                      {p.label}{p.key === 'recovered' && simPending ? ' …' : ''}
                    </button>
                  ))}
                </div>
              </div>
              <p className="faint metric-desc">{PLOTS.find((p) => p.key === plot)!.description}</p>
              <Suspense fallback={<div className="empty">Loading chart…</div>}>
                <ExplorerPlots result={result} kind={plot} simPending={simPending} />
              </Suspense>
            </section>

            <section className="card card-pad">
              <div className="card-title">Coefficient matrix</div>
              <CoefficientTable coefficients={result.coefficients} library={result.library} varNames={names} />
            </section>
          </>
        )}

        <AdvicePanel data={req?.data ?? null} dataKey={dataKey} />
      </div>
    </div>
  )
}

function Stat({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div className="card stat-tile">
      <div className="stat-label">{label}</div>
      <div className="stat-value mono">{value}</div>
      <div className="faint stat-hint">{hint}</div>
    </div>
  )
}
