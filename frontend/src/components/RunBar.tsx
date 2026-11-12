import type { ModelInfo } from '../api'
import { fmtPct, fmtSeconds, modelColor } from '../format'

const SEED_CHOICES = [1, 3, 5]

/** Settings strip: noise level, seeds, models, and the Run button. */
export default function RunBar(props: {
  system: string
  models: ModelInfo[]
  noiseChoices: number[]
  noise: number
  seeds: number
  selectedModels: string[]
  running: boolean
  onNoise: (v: number) => void
  onSeeds: (v: number) => void
  onToggleModel: (name: string) => void
  onRun: () => void
}) {
  const { system, models, noise, seeds, selectedModels, running } = props
  // Pre-run estimate for the button label only. Noise-free data is identical
  // across seeds, so the engine runs it once (engine.benchmarks.grid_settings).
  // The authoritative run count comes back from POST /api/comparisons.
  const datasets = noise > 0 ? seeds : 1
  const eta = models
    .filter((m) => selectedModels.includes(m.name))
    .reduce((t, m) => t + (m.est_seconds[system] ?? 1) * datasets, 0)
  const runs = datasets * selectedModels.length

  return (
    <div className="card runbar">
      <div className="runbar-group">
        <span className="label">Noise</span>
        <div className="segmented">
          {props.noiseChoices.map((v) => (
            <button key={v} className={v === noise ? 'on' : ''} disabled={running}
              onClick={() => props.onNoise(v)}>{fmtPct(v)}</button>
          ))}
        </div>
      </div>

      <div className="runbar-group">
        <span className="label" title="Independent noise draws; scores are the median over them">
          Seeds
        </span>
        <div className="segmented">
          {SEED_CHOICES.map((v) => (
            <button key={v} className={v === seeds ? 'on' : ''} disabled={running}
              onClick={() => props.onSeeds(v)}>{v}</button>
          ))}
        </div>
      </div>

      <div className="runbar-group grow">
        <span className="label">Models</span>
        <div className="chips">
          {models.map((m, i) => {
            const on = selectedModels.includes(m.name)
            const slow = (m.est_seconds[system] ?? 0) > 30
            return (
              <button key={m.name} className={`chip ${on ? 'on' : ''}`} disabled={running}
                aria-pressed={on} aria-label={m.name} onClick={() => props.onToggleModel(m.name)}
                title={`${m.family} · ${Object.entries(m.config)
                  .filter(([, v]) => typeof v !== 'object')
                  .map(([k, v]) => `${k}=${v}`).join(', ')}`}>
                <span className="swatch" style={{ background: modelColor(i) }} />
                {m.name}
                {slow && <span className="chip-note">~{fmtSeconds(m.est_seconds[system])}</span>}
              </button>
            )
          })}
        </div>
      </div>

      <div className="runbar-go">
        <span className="faint runbar-eta">
          {runs} run{runs === 1 ? '' : 's'} · ~{fmtSeconds(eta)}
        </span>
        <button className="btn btn-primary" disabled={running || selectedModels.length === 0}
          onClick={props.onRun}>
          {running ? 'Running…' : 'Run comparison'}
        </button>
      </div>
    </div>
  )
}
