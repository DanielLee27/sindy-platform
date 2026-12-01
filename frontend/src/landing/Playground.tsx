import { useMemo, useState, type CSSProperties } from 'react'
import Equations from './Equations'
import PhasePlot from './PhasePlot'
import { fromSlider, toSlider } from './scale'
import { SYSTEMS, defaultThreshold, fit, thresholdRange, type FitResult, type SystemId, type SystemInfo } from './sindy'

function verdict(r: FitResult, sys: SystemInfo) {
  let extra = 0
  let missing = 0
  r.equations.forEach((eq, i) => eq.terms.forEach((t) => {
    const truthCoef = sys.truth[i].terms.find((u) => u.name === t.name)?.coef ?? 0
    if (t.coef !== 0 && truthCoef === 0) extra++
    if (t.coef === 0 && truthCoef !== 0) missing++
  }))
  const s = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`
  if (!extra && !missing) return { good: true, title: 'Found the exact terms of the true system.', hint: 'Add noise and see how long it holds.' }
  if (extra && !missing) return { good: false, title: `${s(extra, 'extra term')}.`, hint: 'Noise is being fitted as structure. Raise the threshold to drop them.' }
  if (missing && !extra) return { good: false, title: `${s(missing, 'true term')} dropped.`, hint: 'The threshold is cutting real terms. Lower it.' }
  return { good: false, title: `${s(extra, 'extra term')}, ${s(missing, 'missing term')}.`, hint: 'Try less noise, then tune the threshold.' }
}

function Mark({ good }: { good: boolean }) {
  return good ? (
    <svg className="verdict-mark" viewBox="0 0 22 22" aria-hidden="true">
      <circle cx="11" cy="11" r="10" fill="var(--ok)" />
      <path d="M6.5 11.5l3 3 6-6.5" fill="none" stroke="var(--panel)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ) : (
    <svg className="verdict-mark" viewBox="0 0 22 22" aria-hidden="true">
      <circle cx="11" cy="11" r="9.5" fill="none" stroke="var(--rasp)" strokeWidth="1.6" />
      <path d="M11 6.5v6M11 15.2v.3" stroke="var(--rasp)" strokeWidth="2" strokeLinecap="round" />
    </svg>
  )
}

/** "Pick a system": the same fit as the Explorer, small enough to run on every slider move. */
export default function Playground() {
  const [id, setId] = useState<SystemId>('vanderpol')
  const [noise, setNoise] = useState(0.01)
  const [pos, setPos] = useState<Record<string, number>>({})
  const sys = SYSTEMS.find((s) => s.id === id)!
  const range = thresholdRange(id)
  const p = pos[id] ?? toSlider(defaultThreshold(id), range)
  const threshold = fromSlider(p, range)
  const r = useMemo(() => fit(id, { noise, threshold }), [id, noise, threshold])
  const v = verdict(r, sys)
  const ax = sys.vars

  return (
    <section className="sec" id="try" aria-labelledby="try-h">
      <div className="vd-wrap">
        <div className="sec-head">
          <h2 id="try-h">Pick a system and find its equations.</h2>
          <p>
            Each one is simulated, given noise, and handed to videre without the answer. The raspberry
            line is the found model running on its own from the same start. When it traces the data,
            the equations are right.
          </p>
        </div>

        <div className="systems" role="group" aria-label="System">
          {SYSTEMS.map((s) => (
            <button key={s.id} className="vchip" aria-pressed={s.id === id} onClick={() => setId(s.id)}>{s.label}</button>
          ))}
        </div>

        <div className="play">
          <div className="play-plot">
            <p className="play-blurb">{sys.blurb}</p>
            <PhasePlot data={r.data} recovered={r.recovered} axes={sys.plotAxes}
              label={`${sys.label}: measured data and the found model's own simulation, ${ax[sys.plotAxes[0]]} against ${ax[sys.plotAxes[1]]}`} />
            <div className="legend">
              <span><i className="vswatch data" />Measured data</span>
              <span><i className="vswatch model" />Found model, simulated</span>
              <span className="m">{ax[sys.plotAxes[0]]} against {ax[sys.plotAxes[1]]}</span>
            </div>
          </div>

          <div className="play-side">
            <div className="verdict" role="status">
              <Mark good={v.good} />
              <div><strong>{v.title}</strong><span>{v.hint}</span></div>
            </div>

            <Equations equations={r.equations} truth={sys.truth} small showOff={false} />

            <details className="vtruth">
              <summary>Show the true equations</summary>
              <Equations equations={sys.truth} small showOff={false} />
            </details>

            <div className="knobs">
              <div className="knob">
                <label htmlFor="noise">Noise</label>
                <input id="noise" type="range" min={0} max={10} step={0.5} value={noise * 100}
                  style={{ '--fill': `${noise * 1000}%` } as CSSProperties}
                  onChange={(e) => setNoise(Number(e.target.value) / 100)} />
                <output htmlFor="noise">{(noise * 100).toFixed(1)}%</output>
              </div>
              <div className="knob">
                <label htmlFor="thr">Threshold</label>
                <input id="thr" type="range" min={0} max={1000} value={Math.round(p * 1000)}
                  style={{ '--fill': `${p * 100}%` } as CSSProperties}
                  onChange={(e) => setPos({ ...pos, [id]: Number(e.target.value) / 1000 })} />
                <output htmlFor="thr">{threshold < 0.1 ? threshold.toFixed(3) : threshold.toFixed(2)}</output>
              </div>
            </div>

            <div className="stats">
              <div className="stat"><b>{r.kept} of {r.total}</b>terms kept</div>
              <div className="stat"><b>{r.r2.toFixed(3)}</b>R² on the rates of change</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
