import { useEffect, useState } from 'react'
import { historyApi, type RunDetail as Detail, type SystemInfo } from '../../api'
import { fmtDate, fmtNum, fmtPct } from '../../format'

/** Side panel with everything stored about one run. */
export default function RunDetail({ runId, systems, onClose, colorOf }: {
  runId: string
  systems: SystemInfo[]
  onClose: () => void
  colorOf: (model: string) => string
}) {
  const [detail, setDetail] = useState<Detail | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let stop = false
    historyApi.run(runId)
      .then((d) => { if (!stop) { setDetail(d); setError(null) } })
      .catch((e: Error) => { if (!stop) setError(e.message) })
    return () => { stop = true }
  }, [runId])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const loaded = detail?.run.run_id === runId ? detail : null
  const r = loaded?.run
  const sys = r ? systems.find((s) => s.name === r.system) : undefined
  // The true equations in the registry use the system's default parameters;
  // only show them when this run used those same parameters.
  const usesDefaults = !!(sys && loaded && Object.entries(sys.params).every(
    ([k, v]) => Math.abs(Number(loaded.spec[`params.${k}`] ?? v) - v) < 1e-12))
  const vars = sys?.var_names ?? []

  const scores: Array<[string, unknown]> = r ? [
    ['Reconstruction error', r.reconstruction_error], ['Forecast NRMSE', r.forecast_nrmse],
    ['Valid time (s)', r.valid_time], ['Valid time (fraction)', r.valid_time_frac],
    ['Terms', r.n_terms], ['Interpretability', r.interpretability],
    ['Term precision', r.term_precision], ['Term recall', r.term_recall],
    ['Term F1', r.term_f1], ['Coefficient error', r.coef_error],
    ['Stability', r.stability], ['Fit time (s)', r.fit_seconds],
  ] : []

  const kv = (obj: Record<string, unknown>) => (
    <dl className="kv">
      {Object.entries(obj).map(([k, v]) => (
        <div key={k}><dt>{k}</dt><dd className="mono">{typeof v === 'number' ? fmtNum(v, 4) : typeof v === 'string' ? v : JSON.stringify(v)}</dd></div>
      ))}
    </dl>
  )

  return (
    <aside className="drawer" role="dialog" aria-label="Run details">
      <div className="drawer-head">
        <div>
          <div className="drawer-title">
            {r && <span className="swatch" style={{ background: colorOf(r.model_name) }} />}
            {r ? `${r.model_name} on ${r.system}` : 'Run details'}
          </div>
          {r && (
            <div className="faint drawer-sub">
              noise {fmtPct(r.noise)} · seed {r.seed} · dt {r.dt} · {r.n_samples} samples · {fmtDate(r.created_at)}
            </div>
          )}
        </div>
        <button className="btn" onClick={onClose} aria-label="Close details">✕</button>
      </div>

      {error && <div className="error-box">{error}</div>}
      {!loaded && !error && <div className="empty">Loading…</div>}

      {loaded && r && (
        <div className="drawer-body">
          {r.error && <div className="error-box">{r.error}</div>}

          <section>
            <h3 className="drawer-h">Equations</h3>
            {sys && usesDefaults && (
              <pre className="mono eq-block truth-block">{vars.map((v, i) => `d${v}/dt = ${sys.true_equations[i]}`).join('\n')}</pre>
            )}
            {loaded.equations
              ? <pre className="mono eq-block">{loaded.equations.map((e, i) => `d${vars[i] ?? `x${i}`}/dt = ${e.trim()}`).join('\n')}</pre>
              : <div className="faint">No equations stored.</div>}
            <div className="faint drawer-note">{sys && usesDefaults ? 'Top: true system · bottom: recovered' : 'Recovered equations'}</div>
          </section>

          <section>
            <h3 className="drawer-h">Scores</h3>
            <dl className="kv">
              {scores.map(([k, v]) => (
                <div key={k}><dt>{k}</dt><dd className="mono">{typeof v === 'number' ? fmtNum(v, 4) : String(v ?? '–')}</dd></div>
              ))}
            </dl>
          </section>

          <section>
            <h3 className="drawer-h">Model configuration</h3>
            {kv({ ...loaded.config, ...loaded.extra })}
          </section>

          <section>
            <h3 className="drawer-h">Measured data features</h3>
            <p className="faint drawer-note">Computed from the noisy observations alone.</p>
            {kv(loaded.features)}
          </section>

          <section>
            <h3 className="drawer-h">Provenance</h3>
            {kv({ run_id: r.run_id, batch_id: r.batch_id, git_commit: r.git_commit })}
          </section>
        </div>
      )}
    </aside>
  )
}
