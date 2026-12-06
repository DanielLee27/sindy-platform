import type { ModelSummary } from '../api'
import { fmtNum, stabilityTone } from '../format'

/** One compact card per model (right-hand column), with how many score axes
 *  it wins outright or shares. */
export default function ModelCards({ models, best, colorOf, headline = 'reconstruction_error' }: {
  /** the big number: the forecast error for data with no true equations */
  headline?: 'reconstruction_error' | 'forecast_nrmse'
  models: ModelSummary[]
  best: Partial<Record<string, string[]>>
  colorOf: (model: string) => string
}) {
  const wins = (name: string) => Object.values(best).filter((w) => w?.includes(name)).length
  const nAxes = Object.keys(best).length

  return (
    <div className="model-cards">
      {models.map((m) => {
        const w = wins(m.model_name)
        return (
          <div key={m.model_name} className="card model-card"
            style={{ borderTopColor: colorOf(m.model_name) }}>
            <div className="mc-head">
              <span className="mc-name">{m.model_name}</span>
              <span className="pill">{m.family}</span>
            </div>
            <div className="mc-big mono">{fmtNum(m.metrics[headline])}</div>
            <div className="faint mc-sub">{headline === 'forecast_nrmse' ? 'forecast NRMSE' : 'reconstruction error'}</div>
            <div className="mc-pills">
              <span className={`pill ${stabilityTone(m.metrics.stability)}`}>
                {m.metrics.stability ?? '–'} stable
              </span>
              {nAxes > 0 && <span className={`pill ${w ? 'good' : ''}`}>best on {w}/{nAxes}</span>}
            </div>
            <dl className="mc-stats">
              <div><dt>Terms</dt><dd className="mono">{fmtNum(m.metrics.n_terms)}</dd></div>
              <div><dt>Term F1</dt><dd className="mono">{fmtNum(m.metrics.term_f1)}</dd></div>
              <div><dt>Valid time</dt><dd className="mono">{fmtNum(m.metrics.valid_time)} s</dd></div>
              <div><dt>Fit</dt><dd className="mono">{fmtNum(m.metrics.fit_seconds)} s</dd></div>
            </dl>
          </div>
        )
      })}
    </div>
  )
}
