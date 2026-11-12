import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { MetricInfo, MetricKey, ModelSummary } from '../api'
import { fmtNum } from '../format'

/** One horizontal bar per model for the selected score, coloured per model. */
export default function MetricChart({ models, metric, meta, colorOf, best }: {
  models: ModelSummary[]
  metric: MetricKey
  meta: MetricInfo
  colorOf: (model: string) => string
  best: string[]
}) {
  const rows = models.map((m) => ({ name: m.model_name, value: m.metrics[metric] as number | null }))
  // A log axis cannot show 0 or missing values; those models are listed below.
  const plotted = rows.filter((r) => r.value !== null && (!meta.log || r.value > 0))
  const missing = rows.filter((r) => !plotted.includes(r))

  if (plotted.length === 0) {
    return <div className="empty">No values for {meta.label.toLowerCase()} in this batch.</div>
  }

  const values = plotted.map((r) => r.value as number)
  const lo = Math.floor(Math.log10(Math.min(...values)))
  const hi = Math.max(Math.ceil(Math.log10(Math.max(...values))), lo + 1)
  const domain: [number, number] = meta.log ? [10 ** lo, 10 ** hi] : [0, Math.max(...values) * 1.15 || 1]
  // One tick per decade on a log axis (Recharts' default crowds them).
  const ticks = meta.log ? Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i)) : undefined

  return (
    <div>
      <ResponsiveContainer width="100%" height={Math.max(160, plotted.length * 56 + 48)}>
        <BarChart data={plotted} layout="vertical" margin={{ top: 4, right: 64, bottom: 4, left: 8 }}>
          <CartesianGrid horizontal={false} stroke="#26262c" />
          <XAxis type="number" scale={meta.log ? 'log' : 'auto'} domain={domain} ticks={ticks} allowDataOverflow
            tickFormatter={(v: number) => fmtNum(v, 2)} stroke="#65656e" fontSize={12}
            tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="name" width={130} stroke="#9a9aa3" fontSize={13}
            tickLine={false} axisLine={false} />
          <Tooltip cursor={{ fill: 'rgba(255,255,255,0.03)' }}
            contentStyle={{ background: '#1b1b1f', border: '1px solid #34343b', borderRadius: 8 }}
            labelStyle={{ color: '#ececef' }} itemStyle={{ color: '#ececef' }}
            formatter={(v) => [fmtNum(v as number, 4), meta.label]} />
          <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={22} isAnimationActive={false}>
            {plotted.map((r) => (
              <Cell key={r.name} fill={colorOf(r.name)}
                fillOpacity={best.includes(r.name) ? 1 : 0.55} />
            ))}
            <LabelList dataKey="value" position="right" fill="#ececef" fontSize={12}
              formatter={(v) => fmtNum(v as number)} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-note faint">
        {meta.direction === 'lower' ? 'Lower is better' : meta.direction === 'higher' ? 'Higher is better' : ''}
        {meta.log ? ' · log scale' : ''} · median over seeds · best model drawn solid
        {missing.length > 0 && <> · no value for {missing.map((r) => r.name).join(', ')}</>}
      </p>
    </div>
  )
}
