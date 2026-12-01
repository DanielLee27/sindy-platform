import { useState } from 'react'
import { BENCH, MODELS, SCORES, TOTALS, type ScoreKey } from './benchmarkData'

const NOISES = [...new Set(BENCH.map((b) => b.noise))].sort((a, b) => a - b)
const SYSTEM_NAMES = [...new Set(BENCH.map((b) => b.system))]

type Pick = { system: string; model: string } | null

/** Short names for the toggle; the full label and help text show in the readout. */
const SHORT: Record<ScoreKey, string> = { termF1: 'Right terms', fitAccuracy: 'Fit to data' }

/** Single-hue scale: pale for 0, full blue ink for 1. */
function fill(v: number | null) {
  if (v === null) return { background: 'var(--paper-2)', color: 'var(--ink-2)' }
  return {
    background: `color-mix(in oklab, var(--blue) ${Math.round(8 + v * 92)}%, var(--panel))`,
    color: v > 0.5 ? 'var(--panel)' : 'var(--ink)',
  }
}

/**
 * Real recorded runs, as a systems x models grid. The point is the pattern:
 * every column has a weak spot, so which model to use depends on the data.
 */
export default function Benchmarks() {
  const [score, setScore] = useState<ScoreKey>('termF1')
  const [noise, setNoise] = useState(NOISES[1] ?? NOISES[0])
  const [pick, setPick] = useState<Pick>(null)
  const meta = SCORES.find((s) => s.key === score)!
  const cell = (system: string, model: string) => BENCH.find((b) => b.system === system && b.model === model && b.noise === noise)
  const picked = pick && cell(pick.system, pick.model)
  const pct = (n: number) => `${+(n * 100).toFixed(1)}%`

  return (
    <section className="sec" id="models" aria-labelledby="models-h">
      <div className="vd-wrap">
        <div className="sec-head">
          <h2 id="models-h">No model wins everywhere.</h2>
          <p>
            Compare runs every model on the same data and scores them side by side. These are the
            {' '}{TOTALS.runs} runs recorded so far. Every model has a system where it
            struggles, which is why videre compares them instead of betting on one.
          </p>
        </div>

        <div className="bench-controls">
          <div>
            <span className="seg-label">Score</span>
            <div className="seg" role="group" aria-label="Score">
              {SCORES.map((s) => (
                <button key={s.key} aria-pressed={s.key === score} onClick={() => setScore(s.key)}>{SHORT[s.key]}</button>
              ))}
            </div>
          </div>
          <div>
            <span className="seg-label">Noise</span>
            <div className="seg" role="group" aria-label="Noise">
              {NOISES.map((n) => (
                <button key={n} aria-pressed={n === noise} onClick={() => setNoise(n)}>{n === 0 ? 'None' : pct(n)}</button>
              ))}
            </div>
          </div>
        </div>

        <div className="bench">
          <div>
            <table className="heat" onMouseLeave={() => setPick(null)}>
              <caption className="sr-only" style={{ position: 'absolute', left: -9999 }}>
                {meta.label} for each system and model at {noise === 0 ? 'no' : pct(noise)} noise
              </caption>
              <colgroup><col className="rowhead" />{MODELS.map((m) => <col key={m.name} />)}</colgroup>
              <thead>
                <tr>
                  <td />
                  {MODELS.map((m) => <th key={m.name} scope="col">{m.name}</th>)}
                </tr>
              </thead>
              <tbody>
                {SYSTEM_NAMES.map((sys) => (
                  <tr key={sys}>
                    <th scope="row">{sys}</th>
                    {MODELS.map((m) => {
                      const c = cell(sys, m.name)
                      const v = c?.scores[score] ?? null
                      return (
                        <td key={m.name}>
                          <button className="cell" style={fill(v)}
                            onMouseEnter={() => setPick({ system: sys, model: m.name })}
                            onFocus={() => setPick({ system: sys, model: m.name })}
                            aria-label={`${m.name} on ${sys}: ${v === null ? 'no runs' : v.toFixed(2)}`}>
                            {v === null ? 'n/a' : v.toFixed(2)}
                          </button>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="heat-scale" aria-hidden="true">
              0 <i style={{ background: 'linear-gradient(to right, color-mix(in oklab, var(--blue) 8%, var(--panel)), var(--blue))' }} /> 1
            </div>
          </div>

          <div className="bench-note">
            <div className="readout" aria-live="polite">
              {picked && pick ? (
                <>
                  <p><b>{pick.model}</b> on <b>{pick.system}</b>{noise === 0 ? ', no noise' : `, ${pct(noise)} noise`}</p>
                  <p>{meta.label}: {picked.scores[score]?.toFixed(3) ?? 'n/a'}, averaged over {picked.n} run{picked.n === 1 ? '' : 's'}.</p>
                  <p>{MODELS.find((m) => m.name === pick.model)?.blurb}</p>
                </>
              ) : (
                <>
                  <p><b>{meta.label}</b></p>
                  <p>{meta.help}</p>
                  <p>Point at a cell for details.</p>
                </>
              )}
            </div>
            <p>
              Each cell averages 1 to 4 runs, so read them as a pattern, not a precise ranking. In the
              app, every run keeps its settings, scores and equations in History, ready to filter or
              export.
            </p>
            <a className="vbtn vbtn-line vbtn-small" href="#/compare" style={{ justifySelf: 'start' }}>Run a comparison</a>
          </div>
        </div>
      </div>
    </section>
  )
}
