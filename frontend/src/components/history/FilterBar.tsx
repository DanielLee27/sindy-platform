import type { BatchSummary, HistoryFilters, HistoryOverview } from '../../api'
import { fmtDate } from '../../format'

/** Filters for the whole history page: batch, systems, models, status. */
export default function FilterBar({ overview, filters, onChange, colorOf, csvUrl }: {
  overview: HistoryOverview
  filters: HistoryFilters
  onChange: (f: HistoryFilters) => void
  colorOf: (model: string) => string
  csvUrl: string
}) {
  const toggle = (key: 'system' | 'model', value: string) => {
    const cur = filters[key] ?? []
    onChange({ ...filters, [key]: cur.includes(value) ? cur.filter((v) => v !== value) : [...cur, value] })
  }
  const active = !!(filters.batch_id || filters.system?.length || filters.model?.length || filters.status)
  const label = (b: BatchSummary) =>
    `${fmtDate(b.started)} · ${b.n_runs} runs · ${b.systems.length === 1 ? b.systems[0] : `${b.systems.length} systems`}`

  return (
    <div className="card runbar filterbar">
      <div className="runbar-group">
        <label className="label" htmlFor="batch-select">Batch</label>
        <select id="batch-select" className="select" value={filters.batch_id ?? ''}
          onChange={(e) => onChange({ ...filters, batch_id: e.target.value || null })}>
          <option value="">All batches</option>
          {overview.batches.map((b) => <option key={b.batch_id} value={b.batch_id}>{label(b)}</option>)}
        </select>
      </div>

      <div className="runbar-group grow">
        <span className="label">Systems</span>
        <div className="chips">
          {overview.facets.systems.map((s) => {
            const on = filters.system?.includes(s) ?? false
            return <button key={s} className={`chip ${on ? 'on' : ''}`} aria-pressed={on}
              onClick={() => toggle('system', s)}>{s}</button>
          })}
        </div>
      </div>

      <div className="runbar-group grow">
        <span className="label">Models</span>
        <div className="chips">
          {overview.facets.models.map((m) => {
            const on = filters.model?.includes(m) ?? false
            return (
              <button key={m} className={`chip ${on ? 'on' : ''}`} aria-pressed={on}
                onClick={() => toggle('model', m)}>
                <span className="swatch" style={{ background: colorOf(m) }} />{m}
              </button>
            )
          })}
        </div>
      </div>

      <div className="runbar-group">
        <span className="label">Status</span>
        <div className="segmented">
          {([[null, 'All'], ['ok', 'OK'], ['failed', 'Failed']] as const).map(([v, text]) => (
            <button key={text} className={(filters.status ?? null) === v ? 'on' : ''}
              aria-pressed={(filters.status ?? null) === v}
              onClick={() => onChange({ ...filters, status: v })}>{text}</button>
          ))}
        </div>
      </div>

      <div className="runbar-go">
        {active && <button className="btn" onClick={() => onChange({})}>Clear filters</button>}
        <a className="btn" href={csvUrl} download="runs.csv">Download CSV</a>
      </div>
    </div>
  )
}
