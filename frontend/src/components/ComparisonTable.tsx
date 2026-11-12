import type { MetricInfo, ModelSummary } from '../api'
import { fmtNum, stabilityTone } from '../format'

/** Every score axis side by side, one row per model; best value per column
 *  highlighted (the `best` lists come from the backend). */
export default function ComparisonTable({ models, metrics, best, colorOf }: {
  models: ModelSummary[]
  metrics: MetricInfo[]
  best: Partial<Record<string, string[]>>
  colorOf: (model: string) => string
}) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Model</th>
            {metrics.map((m) => (
              <th key={m.key} title={m.description} className={m.direction ? 'num' : ''}>
                {m.label}
                {m.direction && <span className="faint dir">{m.direction === 'lower' ? '↓' : '↑'}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {models.map((row) => (
            <tr key={row.model_name}>
              <td>
                <span className="swatch" style={{ background: colorOf(row.model_name) }} />
                <span className="model-name">{row.model_name}</span>
                <span className="faint runs-n">{row.n_runs} run{row.n_runs === 1 ? '' : 's'}</span>
              </td>
              {metrics.map((m) => {
                const v = row.metrics[m.key]
                if (m.key === 'stability') {
                  return <td key={m.key}><span className={`pill ${stabilityTone(v)}`}>{fmtNum(v)} stable</span></td>
                }
                if (m.key === 'interpretability') {
                  const tone = v === 'parsimonious' ? 'good' : v === 'complex' ? 'warn' : ''
                  return <td key={m.key}>{v ? <span className={`pill ${tone}`}>{v}</span> : '–'}</td>
                }
                const isBest = best[m.key]?.includes(row.model_name)
                return (
                  <td key={m.key} className="num mono">
                    <span className={isBest ? 'best' : ''}>{fmtNum(v)}</span>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
