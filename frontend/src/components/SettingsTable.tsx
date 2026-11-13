import type { MetricInfo, MetricKey, SettingSummary } from '../api'
import { fmtNum, settingLabel } from '../format'

/**
 * One row per dataset setting, one column per model, for the selected score
 * (median over seeds, best in the row highlighted, as on the Streamlit
 * page). Clicking a row opens that dataset's full comparison below.
 */
export default function SettingsTable({ settings, metric, meta, models, colorOf, selected, onSelect }: {
  settings: SettingSummary[]
  metric: MetricKey
  meta: MetricInfo
  models: string[]
  colorOf: (model: string) => string
  selected: number
  onSelect: (index: number) => void
}) {
  return (
    <div className="table-wrap">
      <table className="table settings-table">
        <thead>
          <tr>
            <th>Dataset</th>
            <th className="num">Seeds</th>
            {models.map((m) => (
              <th key={m} className="num">
                <span className="swatch" style={{ background: colorOf(m) }} />{m}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {settings.map((s, i) => {
            const byModel = new Map(s.models.map((m) => [m.model_name, m]))
            const best = s.best[metric] ?? []
            return (
              <tr key={i} className={`clickable ${i === selected ? 'row-selected' : ''}`} tabIndex={0}
                aria-selected={i === selected} onClick={() => onSelect(i)}
                onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(i) } }}>
                <td>{settingLabel(s, settings)}</td>
                <td className="num mono faint">{s.n_seeds}</td>
                {models.map((m) => {
                  const v = byModel.get(m)?.metrics[metric]
                  return (
                    <td key={m} className="num mono">
                      {v === undefined ? '' : <span className={best.includes(m) ? 'best' : ''}>{fmtNum(v)}</span>}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="faint table-note">
        {meta.label}: median over seeds{meta.direction ? ` (${meta.direction} is better)` : ''}. Highlighted = best
        in the row. “–” = no value. Click a row to see that dataset in full below.
      </p>
    </div>
  )
}
