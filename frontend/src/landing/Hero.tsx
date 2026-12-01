import { useEffect, useMemo, useState, type CSSProperties } from 'react'
import Equations from './Equations'
import PhasePlot from './PhasePlot'
import { defaultThreshold, fit, thresholdRange } from './sindy'
import { fromSlider, toSlider } from './scale'

const SYSTEM = 'lorenz' as const
const NOISE = 0.01
const LOAD_MS = 2600

/**
 * The page-load moment: the Lorenz attractor draws itself while the threshold
 * sweeps up from "keep everything" and the 30 candidate terms fall away to the
 * seven that are really there. Afterwards the slider belongs to the reader.
 */
export default function Hero() {
  const range = thresholdRange(SYSTEM)
  const target = toSlider(defaultThreshold(SYSTEM), range)
  const reduce = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches, [])
  const [pos, setPos] = useState(reduce ? target : 0)
  const [progress, setProgress] = useState(reduce ? 1 : 0)

  useEffect(() => {
    if (reduce) return
    let raf = 0
    const t0 = performance.now()
    const tick = (now: number) => {
      const k = Math.min(1, (now - t0) / LOAD_MS)
      const ease = 1 - Math.pow(1 - k, 3)
      setProgress(ease)
      // terms start dropping once the shape is recognisable
      setPos(Math.max(0, (k - 0.25) / 0.75) * target)
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [reduce, target])

  const threshold = fromSlider(pos, range)
  const result = useMemo(() => fit(SYSTEM, { noise: NOISE, threshold }), [threshold])

  return (
    <header className="hero">
      <div className="vd-wrap">
        <div className="hero-top">
          <div>
            <h1>See the equations behind your data.</h1>
            <p className="hero-lede">
              videre looks at a time series and writes down the few terms that drive it. You get
              equations you can read, check against the truth and simulate forward, not a black box.
            </p>
            <div className="hero-actions">
              <a className="vbtn vbtn-ink" href="#/explorer">Open the Explorer</a>
              <a className="vbtn vbtn-line" href="#try">Try it on this page</a>
            </div>
            <p className="hero-note">Everything on this page runs in your browser. Nothing is uploaded.</p>
          </div>
          <div className="hero-plot">
            <PhasePlot data={result.data} axes={[0, 2]} progress={progress}
              label="The Lorenz attractor, drawn from the data the equations below were found in" />
            <span className="plot-caption">Lorenz system, 1% noise, x against z</span>
          </div>
        </div>

        <section className="instrument" aria-label="Recovered Lorenz equations">
          <div className="instrument-head">
            <p>
              Grey terms are candidates videre considered and threw out; blue terms are the ones it
              kept. Drag the threshold to see the menu shrink to the real Lorenz equations, or grow
              back into noise.
            </p>
          </div>
          <Equations equations={result.equations} />
          <div className="dial">
            <label htmlFor="hero-threshold">Threshold</label>
            <input id="hero-threshold" type="range" min={0} max={1000} value={Math.round(pos * 1000)}
              style={{ '--fill': `${pos * 100}%` } as CSSProperties}
              onChange={(e) => { setProgress(1); setPos(Number(e.target.value) / 1000) }}
              aria-describedby="hero-kept" />
            <output id="hero-kept" htmlFor="hero-threshold">
              {result.kept} of {result.total} kept{result.termsCorrect ? ', all correct' : ''}
            </output>
          </div>
        </section>
      </div>
    </header>
  )
}
