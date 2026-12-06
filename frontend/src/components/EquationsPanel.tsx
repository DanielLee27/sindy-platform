import type { Run, SystemInfo } from '../api'

/** The true system (when known) next to each model's recovered equations (first seed). */
export default function EquationsPanel({ system, runs, order, colorOf }: {
  system: SystemInfo
  runs: Run[]
  order: string[]
  colorOf: (model: string) => string
}) {
  const firstRun = (model: string) =>
    runs.filter((r) => r.model_name === model).sort((a, b) => a.seed - b.seed)[0]
  const vars = system.var_names

  return (
    <div className="eq-grid">
      {system.true_equations.length > 0 && (
        <div className="eq-card truth">
          <div className="eq-title">True system</div>
          <pre className="mono">{vars.map((v, i) => `d${v}/dt = ${system.true_equations[i]}`).join('\n')}</pre>
        </div>
      )}
      {order.map((model) => {
        const r = firstRun(model)
        if (!r) return null
        return (
          <div key={model} className="eq-card">
            <div className="eq-title">
              <span className="swatch" style={{ background: colorOf(model) }} />
              {model}
              <span className="faint">seed {r.seed}</span>
            </div>
            {r.status !== 'ok' || !r.equations
              ? <div className="error-box">{r.error ?? 'No equations returned'}</div>
              : <pre className="mono">{r.equations.map((e, i) => `d${vars[i] ?? `x${i}`}/dt = ${e.trim()}`).join('\n')}</pre>}
          </div>
        )
      })}
    </div>
  )
}
