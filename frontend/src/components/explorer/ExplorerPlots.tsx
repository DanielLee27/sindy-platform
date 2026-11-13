import { useMemo } from 'react'
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts'
import type { FitResult } from '../../api'
import { fmtNum, modelColor } from '../../format'

export type PlotKind = 'phase' | 'trajectories' | 'recovered'

const AXIS = { stroke: '#65656e', fontSize: 11, tickLine: false, axisLine: false } as const
const GRID = '#26262c'
const TOOLTIP = {
  contentStyle: { background: '#1b1b1f', border: '1px solid #34343b', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: '#ececef' },
  itemStyle: { color: '#ececef' },
}
const tick = (v: number) => fmtNum(v, 3)
const SIM_COLOR = '#ececef'

/**
 * The three Explorer plots, drawn from the (thinned) series the API returns:
 * every pair of variables against each other, each variable over time, and
 * the data next to a forward simulation of the recovered equations.
 */
export default function ExplorerPlots({ result, kind, simPending }: {
  result: FitResult
  kind: PlotKind
  simPending: boolean
}) {
  const { t, x, x_sim: sim } = result.series
  const vars = result.var_names

  // Rows for the time plots: {t, v0, v1, ..., s0, s1, ...}
  const rows = useMemo(() => t.map((tv, k) => {
    const row: Record<string, number | undefined> = { t: tv }
    x.forEach((col, i) => { row[`v${i}`] = col[k] })
    sim?.forEach((col, i) => { row[`s${i}`] = col[k] })  // undefined past an early stop
    return row
  }), [t, x, sim])

  if (kind === 'phase') {
    if (vars.length < 2) return <div className="empty">A phase portrait needs at least two variables.</div>
    const pairs: Array<[number, number]> = []
    for (let i = 0; i < vars.length; i++) for (let j = i + 1; j < vars.length; j++) pairs.push([i, j])
    return (
      <div className="phase-grid">
        {pairs.map(([i, j]) => (
          <PhasePanel key={`${i}-${j}`} xs={x[i]} ys={x[j]} xName={vars[i]} yName={vars[j]}
            height={pairs.length === 1 ? 340 : 240} />
        ))}
      </div>
    )
  }

  if (kind === 'recovered') {
    if (simPending) return <div className="empty">Simulating the recovered equations…</div>
    if (!sim) return <div className="empty">No simulation for this fit (see the notes above).</div>
  }

  const showSim = kind === 'recovered'
  return (
    <div className="stack-charts">
      {vars.map((v, i) => (
        <div key={v} className="trend-panel">
          <div className="trend-title mono">{v}</div>
          <ResponsiveContainer width="100%" height={vars.length > 2 ? 150 : 180}>
            <LineChart data={rows} syncId="explorer-time" margin={{ top: 4, right: 12, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={tick} {...AXIS}
                hide={i < vars.length - 1} />
              <YAxis domain={['auto', 'auto']} tickFormatter={tick} width={52} {...AXIS} />
              <Tooltip {...TOOLTIP} labelFormatter={(l) => `t = ${fmtNum(l as number, 4)}`}
                formatter={(val, name) => [fmtNum(val as number, 4), name]} />
              {showSim && i === 0 && <Legend verticalAlign="top" height={22} iconType="plainline" wrapperStyle={{ fontSize: 12 }} />}
              <Line dataKey={`v${i}`} name="Data" stroke={modelColor(i)} dot={false} strokeWidth={1.4}
                isAnimationActive={false} />
              {showSim && (
                <Line dataKey={`s${i}`} name="Recovered model" stroke={SIM_COLOR} strokeDasharray="5 4"
                  dot={false} strokeWidth={1.2} isAnimationActive={false} connectNulls={false} />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ))}
      <p className="chart-note faint">
        {showSim
          ? 'Solid: data · dashed: the recovered equations integrated from the first data point.'
          : 'Each variable over time.'}
        {result.series.stride > 1 && ` Every ${result.series.stride}th sample is drawn.`}
        {result.scaled && ' Values are z-scored.'}
      </p>
    </div>
  )
}

function PhasePanel({ xs, ys, xName, yName, height }: {
  xs: number[]; ys: number[]; xName: string; yName: string; height: number
}) {
  const pts = useMemo(() => xs.map((a, k) => ({ a, b: ys[k] })), [xs, ys])
  return (
    <div className="trend-panel">
      <div className="trend-title mono">{yName} vs {xName}</div>
      <ResponsiveContainer width="100%" height={height}>
        <ScatterChart margin={{ top: 4, right: 12, bottom: 16, left: 0 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="a" type="number" name={xName} domain={['auto', 'auto']} tickFormatter={tick} {...AXIS}
            label={{ value: xName, position: 'insideBottom', offset: -8, fill: '#9a9aa3', fontSize: 12 }} />
          <YAxis dataKey="b" type="number" name={yName} domain={['auto', 'auto']} tickFormatter={tick} width={52} {...AXIS}
            label={{ value: yName, angle: -90, position: 'insideLeft', fill: '#9a9aa3', fontSize: 12 }} />
          {/* The path in time order; no markers (thousands of dots would hide the curve). */}
          <Scatter data={pts} line={{ stroke: modelColor(0), strokeWidth: 1, strokeOpacity: 0.85 }}
            shape={() => <g />} isAnimationActive={false} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}
