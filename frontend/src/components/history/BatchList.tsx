import type { BatchSummary } from '../../api'
import { fmtDate, fmtPct } from '../../format'

/** One card per batch (newest first). Click to filter the page to it. */
export default function BatchList({ batches, selected, onSelect, colorOf }: {
  batches: BatchSummary[]
  selected: string | null | undefined
  onSelect: (batchId: string | null) => void
  colorOf: (model: string) => string
}) {
  if (batches.length === 0) return <div className="faint">No batches yet.</div>
  return (
    <div className="model-cards">
      {batches.map((b) => {
        const on = b.batch_id === selected
        return (
          <div key={b.batch_id} className={`card batch-card ${on ? 'selected' : ''}`}>
            <button className="batch-main" onClick={() => onSelect(on ? null : b.batch_id)}
              aria-pressed={on} aria-label={`Filter to batch ${b.batch_id}`}>
              <div className="mc-head">
                <span className="mc-name">{fmtDate(b.started)}</span>
                <span className="pill">{b.n_runs} runs</span>
              </div>
              <div className="batch-systems">{b.systems.join(', ')}</div>
              <div className="faint batch-meta">
                noise {b.noises.map(fmtPct).join(', ')} · {b.n_settings} setting{b.n_settings === 1 ? '' : 's'}
              </div>
              <div className="batch-models">
                {b.models.map((m) => (
                  <span key={m} className="batch-model"><span className="swatch" style={{ background: colorOf(m) }} />{m}</span>
                ))}
              </div>
              <div className="mc-pills">
                <span className={`pill ${b.n_stable === b.n_runs ? 'good' : b.n_stable === 0 ? 'bad' : 'warn'}`}>
                  {b.n_stable}/{b.n_runs} stable
                </span>
                {b.n_failed > 0 && <span className="pill bad">{b.n_failed} failed</span>}
                <span className="pill mono" title="Code version that produced these runs">{b.git_commit ?? 'no commit'}</span>
              </div>
            </button>
            {b.n_settings === 1 && (
              <a className="batch-open" href={`#/compare/${b.batch_id}`}>Open in Compare →</a>
            )}
          </div>
        )
      })}
    </div>
  )
}
