import type { Comparison } from '../api'
import { fmtSeconds } from '../format'

/** Live job status while the engine works; a compact summary once done. */
export default function ProgressStrip({ job, onCancel }: {
  job: Comparison
  onCancel: () => void
}) {
  const frac = job.total ? job.done / job.total : 0
  const running = job.state === 'running'
  const tone = { running: '', done: 'good', failed: 'bad', cancelled: 'warn' }[job.state]

  return (
    <div className="card progress">
      <div className="progress-row">
        <span className={`pill ${tone}`}>{job.state}</span>
        <span className="mono">{job.done} / {job.total} runs</span>
        {job.elapsed_seconds !== null && (
          <span className="faint">
            {fmtSeconds(job.elapsed_seconds)} elapsed
            {running && job.eta_seconds ? ` · est. ${fmtSeconds(job.eta_seconds)}` : ''}
          </span>
        )}
        <span className="faint progress-id mono">
          batch {job.batch_id}{job.git_commit ? ` · code ${job.git_commit}` : ''}
        </span>
        {running && <button className="btn" onClick={onCancel}>Cancel</button>}
      </div>
      {running && (
        <div className="bar" role="progressbar" aria-valuenow={Math.round(frac * 100)}
          aria-valuemin={0} aria-valuemax={100}>
          <div className={`bar-fill ${job.done === 0 ? 'indeterminate' : ''}`}
            style={{ width: `${Math.max(frac * 100, 4)}%` }} />
        </div>
      )}
      {job.state === 'failed' && (
        <div className="error-box" style={{ marginTop: 12 }}>
          The engine process stopped early. {job.done} of {job.total} runs were logged.
          {job.log_tail && <pre className="mono">{job.log_tail}</pre>}
        </div>
      )}
    </div>
  )
}
