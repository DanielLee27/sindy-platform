import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { historyApi, type HistoryFilters, type HistoryOverview, type Options, type RunRow, type Trend } from '../api'
import BatchList from '../components/history/BatchList'
import FilterBar from '../components/history/FilterBar'
import RunDetail from '../components/history/RunDetail'
import RunsTable from '../components/history/RunsTable'
import StatTiles from '../components/history/StatTiles'
import { modelColor } from '../format'

// Recharts is large; load it only when a chart is on screen.
const TrendChart = lazy(() => import('../components/history/TrendChart'))

const PAGE = 25

/**
 * Run history: everything in the run store, from this app, the Streamlit app
 * and the CLI. Filtering, sorting, paging and aggregation happen in the
 * backend; this component only holds UI state and renders the answers.
 */
export default function HistoryView({ options }: { options: Options }) {
  const [overview, setOverview] = useState<HistoryOverview | null>(null)
  const [filters, setFilters] = useState<HistoryFilters>({})
  const [metric, setMetric] = useState('reconstruction_error')
  const [trend, setTrend] = useState<Trend | null>(null)
  const [page, setPage] = useState<{ total: number; runs: RunRow[] } | null>(null)
  const [sort, setSort] = useState('created_at')
  const [order, setOrder] = useState<'asc' | 'desc'>('desc')
  const [offset, setOffset] = useState(0)
  const [openRun, setOpenRun] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [reload, setReload] = useState(0)

  const fail = (e: Error) => setError(`Could not load the run history: ${e.message}`)

  useEffect(() => {
    let stop = false
    historyApi.overview().then((o) => { if (!stop) setOverview(o) }).catch((e) => { if (!stop) fail(e) })
    return () => { stop = true }
  }, [reload])

  useEffect(() => {
    let stop = false
    historyApi.trend(metric, filters).then((t) => { if (!stop) setTrend(t) }).catch((e) => { if (!stop) fail(e) })
    return () => { stop = true }
  }, [metric, filters, reload])

  useEffect(() => {
    let stop = false
    historyApi.runs(filters, sort, order, PAGE, offset)
      .then((p) => { if (!stop) setPage(p) }).catch((e) => { if (!stop) fail(e) })
    return () => { stop = true }
  }, [filters, sort, order, offset, reload])

  const changeFilters = (f: HistoryFilters) => { setFilters(f); setOffset(0) }
  const changeSort = (key: string) => {
    if (key === sort) setOrder(order === 'asc' ? 'desc' : 'asc')
    else { setSort(key); setOrder(key === 'created_at' ? 'desc' : 'asc') }
    setOffset(0)
  }
  const closeRun = useCallback(() => setOpenRun(null), [])

  // Same colours as the Compare view: by position in the engine registry.
  const colorOf = useMemo(() => {
    const idx = new Map(options.models.map((m, i) => [m.name, i]))
    return (name: string) => modelColor(idx.get(name) ?? options.models.length)
  }, [options.models])

  if (error) return <div className="error-box">{error}</div>
  if (!overview) return <div className="card empty">Loading run history…</div>
  if (overview.totals.runs === 0) {
    return (
      <section className="card empty">
        No runs logged yet. Start one on the <a href="#/compare">Compare</a> page, or run
        <pre className="mono">.venv\Scripts\python.exe -m engine.run_benchmark</pre>
      </section>
    )
  }

  const meta = overview.trend_metrics.find((m) => m.key === metric) ?? overview.trend_metrics[0]

  return (
    <>
      <StatTiles totals={overview.totals} />
      <FilterBar overview={overview} filters={filters} onChange={changeFilters} colorOf={colorOf}
        csvUrl={historyApi.csvUrl(filters)} />

      <div className="results-grid">
        <div className="results-main">
          <section className="card card-pad">
            <div className="chart-head">
              <div className="card-title" style={{ margin: 0 }}>{meta.label} vs noise</div>
              <div className="segmented">
                {overview.trend_metrics.map((m) => (
                  <button key={m.key} className={m.key === metric ? 'on' : ''} aria-pressed={m.key === metric}
                    aria-label={m.label} title={m.description} onClick={() => setMetric(m.key)}>{m.label}</button>
                ))}
              </div>
            </div>
            <p className="faint metric-desc">{meta.description}</p>
            <Suspense fallback={<div className="empty">Loading chart…</div>}>
              {trend ? <TrendChart trend={trend} meta={meta} colorOf={colorOf} /> : <div className="empty">Loading…</div>}
            </Suspense>
          </section>

          <section className="card">
            <div className="card-title card-pad" style={{ paddingBottom: 0 }}>
              Runs
              <button className="btn btn-small" style={{ marginLeft: 'auto' }} onClick={() => setReload((n) => n + 1)}>
                Refresh
              </button>
            </div>
            {page
              ? <RunsTable runs={page.runs} total={page.total} sort={sort} order={order} offset={offset}
                  limit={PAGE} onSort={changeSort} onPage={setOffset} onOpen={setOpenRun}
                  colorOf={colorOf} selectedRun={openRun} />
              : <div className="empty">Loading…</div>}
          </section>
        </div>

        <aside className="results-side">
          <div className="side-title">Batches</div>
          <BatchList batches={overview.batches} selected={filters.batch_id} colorOf={colorOf}
            onSelect={(b) => changeFilters({ ...filters, batch_id: b })} />
        </aside>
      </div>

      {openRun && <RunDetail runId={openRun} systems={options.systems} onClose={closeRun} colorOf={colorOf} />}
    </>
  )
}
