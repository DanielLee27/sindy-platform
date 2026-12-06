import type { ModelInfo } from '../api'
import { fmtPct, fmtSeconds, modelColor, toggle } from '../format'

const SEED_CHOICES = [1, 3, 5, 10]
const SAMPLE_CHOICES = [1000, 2000, 5000, 10000, 20000]

/** Settings strip: noise levels, seeds, sampling, models, and the Run button. */
export default function RunBar(props: {
  systems: string[]
  models: ModelInfo[]
  noiseChoices: number[]
  dtChoices: number[]
  noises: number[]
  seeds: number
  dts: number[]
  nSamples: number
  selectedModels: string[]
  running: boolean
  /** an uploaded CSV is being compared: the benchmark grid settings do not apply */
  ownData?: boolean
  /** from POST /api/comparisons/plan; null while loading or with no models */
  plan: { n_datasets: number; total_runs: number; eta_seconds: number } | null
  onNoises: (v: number[]) => void
  onSeeds: (v: number) => void
  onDts: (v: number[]) => void
  onSamples: (v: number) => void
  onToggleModel: (name: string) => void
  onRun: () => void
}) {
  const { systems, models, noises, seeds, dts, nSamples, selectedModels, running, plan } = props
  const gridOff = running || !!props.ownData
  const sampleChoices = SAMPLE_CHOICES.includes(nSamples) ? SAMPLE_CHOICES : [...SAMPLE_CHOICES, nSamples].sort((a, b) => a - b)
  const seedChoices = SEED_CHOICES.includes(seeds) ? SEED_CHOICES : [...SEED_CHOICES, seeds].sort((a, b) => a - b)

  return (
    <div className="card runbar">
      <div className="runbar-group">
        <span className="label" title="Relative noise: std = this fraction of each variable's std. Pick one or more.">
          Noise levels
        </span>
        <div className="segmented" role="group" aria-label="Noise levels">
          {props.noiseChoices.map((v) => (
            <button key={v} className={noises.includes(v) ? 'on' : ''} disabled={gridOff}
              aria-pressed={noises.includes(v)} onClick={() => props.onNoises(toggle(noises, v))}>{fmtPct(v)}</button>
          ))}
        </div>
      </div>

      <div className="runbar-group">
        <span className="label" title="Independent noise draws per level; scores are the median over them. Noise-free data is identical across seeds, so it runs once.">
          Seeds
        </span>
        <div className="segmented">
          {seedChoices.map((v) => (
            <button key={v} className={v === seeds ? 'on' : ''} disabled={gridOff}
              aria-pressed={v === seeds} onClick={() => props.onSeeds(v)}>{v}</button>
          ))}
        </div>
      </div>

      <div className="runbar-group">
        <span className="label" title="Sampling interval of the simulated data. Pick one or more.">Sampling dt</span>
        <div className="segmented" role="group" aria-label="Sampling intervals">
          {props.dtChoices.map((v) => (
            <button key={v} className={dts.includes(v) ? 'on' : ''} disabled={gridOff}
              aria-pressed={dts.includes(v)} onClick={() => props.onDts(toggle(dts, v))}>{v}</button>
          ))}
        </div>
      </div>

      <div className="runbar-group">
        <label className="label" htmlFor="n-samples" title="80% is used for fitting, the last 20% for the forecast.">
          Samples per dataset
        </label>
        <select id="n-samples" className="select select-compact" value={nSamples} disabled={gridOff}
          onChange={(e) => props.onSamples(Number(e.target.value))}>
          {sampleChoices.map((v) => <option key={v} value={v}>{v.toLocaleString()}</option>)}
        </select>
      </div>

      <div className="runbar-group grow">
        <span className="label">Models</span>
        <div className="chips">
          {models.map((m, i) => {
            const on = selectedModels.includes(m.name)
            // the slowest selected system decides whether to warn
            const secs = Math.max(0, ...systems.map((s) => m.est_seconds[s] ?? 0))
            return (
              <button key={m.name} className={`chip ${on ? 'on' : ''}`} disabled={running}
                aria-pressed={on} aria-label={m.name} onClick={() => props.onToggleModel(m.name)}
                title={`${m.family} · ${Object.entries(m.config)
                  .filter(([, v]) => typeof v !== 'object')
                  .map(([k, v]) => `${k}=${v}`).join(', ')}`}>
                <span className="swatch" style={{ background: modelColor(i) }} />
                {m.name}
                {secs > 30 && <span className="chip-note">~{fmtSeconds(secs)} each</span>}
              </button>
            )
          })}
        </div>
      </div>

      <div className="runbar-go">
        <span className="faint runbar-eta">
          {plan
            ? <>{plan.n_datasets} dataset{plan.n_datasets === 1 ? '' : 's'} × {selectedModels.length} model{selectedModels.length === 1 ? '' : 's'} = {plan.total_runs} run{plan.total_runs === 1 ? '' : 's'} · ~{fmtSeconds(plan.eta_seconds)}</>
            : selectedModels.length ? '…' : 'Select a model'}
        </span>
        <button className="btn btn-primary" disabled={running || selectedModels.length === 0}
          onClick={props.onRun}>
          {running ? 'Running…' : 'Run comparison'}
        </button>
      </div>
    </div>
  )
}
