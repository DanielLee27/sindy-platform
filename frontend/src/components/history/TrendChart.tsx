import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Trend, TrendMetric } from '../../api'
import { fmtNum, fmtPct } from '../../format'

/**
 * Score vs noise level: one small chart per system (each with its own
 * y-axis, since error scales differ by orders of magnitude between systems),
 * one line per model. Points are aggregates computed by the backend.
 */
export default function TrendChart({ trend, meta, colorOf }: {
  trend: Trend
  meta: TrendMetric
  colorOf: (model: string) => string
}) {
  if (trend.panels.length === 0) return <div className="empty">No runs match these filters.</div>

  return (
    <>
      <div className="trend-grid">
        {trend.panels.map((p) => {
          const rows = meta.log
            // a log axis cannot show 0 or negative values; drop those points
            ? p.rows.map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) =>
                [k, k === 'noise' || k.endsWith('__n') || v > 0 ? v : null])))
            : p.rows
          const values = rows.flatMap((r) => p.models.map((m) => r[m])).filter((v): v is number => typeof v === 'number')
          if (values.length === 0) {
            return (
              <div key={p.system} className="trend-panel">
                <div className="trend-title">{p.system}</div>
                <div className="empty small">No values</div>
              </div>
            )
          }
          const lo = Math.floor(Math.log10(Math.min(...values)))
          const hi = Math.max(Math.ceil(Math.log10(Math.max(...values))), lo + 1)
          const ticks = meta.log ? Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i)) : undefined
          return (
            <div key={p.system} className="trend-panel">
              <div className="trend-title">{p.system}</div>
              <ResponsiveContainer width="100%" height={190}>
                <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} stroke="#26262c" />
                  <XAxis dataKey="noise" type="category" tickFormatter={(v: number) => fmtPct(v)}
                    stroke="#65656e" fontSize={11} tickLine={false} axisLine={false} />
                  <YAxis scale={meta.log ? 'log' : 'auto'} domain={meta.log ? [10 ** lo, 10 ** hi] : ['auto', 'auto']}
                    ticks={ticks} allowDataOverflow tickFormatter={(v: number) => fmtNum(v, 2)}
                    stroke="#65656e" fontSize={11} tickLine={false} axisLine={false} width={52} />
                  <Tooltip
                    contentStyle={{ background: '#1b1b1f', border: '1px solid #34343b', borderRadius: 8, fontSize: 12 }}
                    labelStyle={{ color: '#ececef' }} labelFormatter={(v) => `${p.system} · noise ${fmtPct(Number(v))}`}
                    formatter={(v, name, item) => {
                      const n = (item?.payload as Record<string, number> | undefined)?.[`${String(name)}__n`]
                      return [`${fmtNum(v as number, 4)}${n ? `  (${n} run${n === 1 ? '' : 's'})` : ''}`, String(name)]
                    }} />
                  {p.models.map((m) => (
                    <Line key={m} dataKey={m} name={m} stroke={colorOf(m)} strokeWidth={2}
                      dot={{ r: 3, fill: colorOf(m), strokeWidth: 0 }} activeDot={{ r: 5 }}
                      connectNulls isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )
        })}
      </div>
      <p className="chart-note faint">
        {meta.direction === 'lower' ? 'Lower is better' : 'Higher is better'}
        {meta.log ? ' · log scale' : ''} · {trend.aggregate === 'mean' ? 'mean' : 'median'} over seeds
        · hover a point for the number of runs behind it
      </p>
      {trend.mixed_sampling && (
        <p className="warn-text chart-note">
          The selection mixes different sampling intervals or dataset lengths; they are pooled in
          each point. Filter to one batch to compare like with like.
        </p>
      )}
    </>
  )
}
