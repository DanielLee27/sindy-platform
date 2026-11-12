import type { RunRow } from '../../api'
import { fmtDate, fmtNum, fmtPct } from '../../format'

type Col = { key: keyof RunRow; label: string; num?: boolean; title?: string }

const COLUMNS: Col[] = [
  { key: 'created_at', label: 'Logged' },
  { key: 'system', label: 'System' },
  { key: 'noise', label: 'Noise', num: true },
  { key: 'seed', label: 'Seed', num: true },
  { key: 'model_name', label: 'Model' },
  { key: 'stability', label: 'Stability' },
  { key: 'reconstruction_error', label: 'Recon. error', num: true, title: 'Vector-field error (lower is better)' },
  { key: 'forecast_nrmse', label: 'Forecast NRMSE', num: true, title: 'Lower is better; blank if diverged' },
  { key: 'valid_time', label: 'Valid t (s)', num: true, title: 'Higher is better' },
  { key: 'n_terms', label: 'Terms', num: true },
  { key: 'term_f1', label: 'Term F1', num: true, title: 'Structure recovery, 1 = exact terms' },
  { key: 'fit_seconds', label: 'Fit (s)', num: true },
]

/** Server-sorted, server-paged table of individual runs. */
export default function RunsTable({ runs, total, sort, order, offset, limit, onSort, onPage, onOpen, colorOf, selectedRun }: {
  runs: RunRow[]
  total: number
  sort: string
  order: 'asc' | 'desc'
  offset: number
  limit: number
  onSort: (key: string) => void
  onPage: (offset: number) => void
  onOpen: (runId: string) => void
  colorOf: (model: string) => string
  selectedRun: string | null
}) {
  const cell = (r: RunRow, c: Col) => {
    const v = r[c.key]
    if (c.key === 'created_at') return <span className="muted">{fmtDate(v as string)}</span>
    if (c.key === 'noise') return fmtPct(v as number)
    if (c.key === 'model_name') {
      return <><span className="swatch" style={{ background: colorOf(r.model_name) }} /><span className="model-name">{r.model_name}</span></>
    }
    if (c.key === 'stability') {
      if (r.status !== 'ok') return <span className="pill bad">failed</span>
      return <span className={`pill ${v === 'stable' ? 'good' : 'bad'}`}>{v}</span>
    }
    return typeof v === 'number' ? fmtNum(v) : (v ?? '–')
  }

  const last = Math.min(offset + limit, total)
  return (
    <>
      <div className="table-wrap">
        <table className="table runs-table">
          <thead>
            <tr>
              {COLUMNS.map((c) => {
                const active = sort === c.key
                return (
                  <th key={c.key} className={c.num ? 'num' : ''} title={c.title}
                    aria-sort={active ? (order === 'asc' ? 'ascending' : 'descending') : 'none'}>
                    <button className="th-sort" onClick={() => onSort(c.key)}>
                      {c.label}<span className={`sort-ind ${active ? 'on' : ''}`}>{active && order === 'asc' ? '▲' : '▼'}</span>
                    </button>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.run_id} className={`clickable ${r.run_id === selectedRun ? 'row-selected' : ''}`}
                onClick={() => onOpen(r.run_id)} tabIndex={0}
                onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(r.run_id) } }}>
                {COLUMNS.map((c) => (
                  <td key={c.key} className={c.num ? 'num mono' : ''}>{cell(r, c)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pager">
        <span className="faint">{total ? `${offset + 1}–${last} of ${total.toLocaleString()} runs` : 'No runs'} · click a row for details</span>
        <div className="pager-buttons">
          <button className="btn" disabled={offset === 0} onClick={() => onPage(Math.max(0, offset - limit))}>← Previous</button>
          <button className="btn" disabled={last >= total} onClick={() => onPage(offset + limit)}>Next →</button>
        </div>
      </div>
    </>
  )
}
