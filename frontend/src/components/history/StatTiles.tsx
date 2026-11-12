import type { HistoryOverview } from '../../api'

/** Headline counts across the whole run store (top row, like index tiles). */
export default function StatTiles({ totals }: { totals: HistoryOverview['totals'] }) {
  const tiles: Array<[string, number, string]> = [
    ['Runs logged', totals.runs, 'every model × dataset evaluation'],
    ['Batches', totals.batches, 'one per comparison or CLI invocation'],
    ['Systems', totals.systems, 'benchmark systems covered'],
    ['Models', totals.models, 'model families compared'],
    ['Failed runs', totals.failed, 'fits or scoring that raised'],
  ]
  return (
    <div className="tiles stat-tiles">
      {tiles.map(([label, value, hint]) => (
        <div key={label} className="card stat-tile">
          <div className="stat-label">{label}</div>
          <div className={`stat-value mono ${label === 'Failed runs' && value > 0 ? 'bad-text' : ''}`}>
            {value.toLocaleString()}
          </div>
          <div className="faint stat-hint">{hint}</div>
        </div>
      ))}
    </div>
  )
}
