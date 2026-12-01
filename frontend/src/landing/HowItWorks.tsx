/** Four real stages of a fit, each with a small drawing of what happens at that stage. */

const wave = Array.from({ length: 60 }, (_, i) => {
  const t = i / 59
  return `${(t * 240).toFixed(1)},${(37 - 26 * Math.sin(t * 11) * Math.exp(-t * 0.6) + 4 * Math.sin(t * 47)).toFixed(1)}`
}).join(' ')

const terms = ['1', 'x', 'y', 'x²', 'xy', 'y²', 'x³', 'x²y', 'xy²', 'y³']
const kept = new Set(['x', 'y', 'x²y'])

function Library({ sparse }: { sparse: boolean }) {
  return (
    <svg viewBox="0 0 240 74" aria-hidden="true">
      {terms.map((t, i) => {
        const x = (i % 5) * 48
        const y = Math.floor(i / 5) * 38
        const on = !sparse || kept.has(t)
        return (
          <g key={t} opacity={on ? 1 : 0.35}>
            <rect x={x + 1} y={y + 1} width={44} height={32} rx={6} fill={on && sparse ? 'var(--blue-soft)' : 'none'}
              stroke={on && sparse ? 'var(--blue)' : 'var(--rule)'} />
            <text x={x + 23} y={y + 22} textAnchor="middle" fontFamily="var(--math)" fontStyle="italic" fontSize="15"
              fill={on && sparse ? 'var(--blue)' : 'var(--ink-2)'}>{t}</text>
          </g>
        )
      })}
    </svg>
  )
}

const STEPS = [
  {
    title: 'Bring a time series',
    body: 'Pick one of five benchmark systems with known equations, or upload a CSV of your own measurements.',
    art: (
      <svg viewBox="0 0 240 74" aria-hidden="true">
        <polyline points={wave} fill="none" stroke="var(--blue)" strokeWidth="1.5" strokeLinejoin="round" />
      </svg>
    ),
  },
  {
    title: 'Lay out the candidates',
    body: 'videre builds a menu of possible terms: polynomials, sines and cosines, or both. The true equation is somewhere in it.',
    art: <Library sparse={false} />,
  },
  {
    title: 'Keep the few that matter',
    body: 'Sparse regression fits every term, then drops the small ones and refits, until only the terms that carry the motion are left.',
    art: <Library sparse />,
  },
  {
    title: 'Check it, and keep a record',
    body: 'Compare against the true equations, simulate the model forward, and score it. Every comparison run is logged so you can come back to it.',
    art: (
      <svg viewBox="0 0 240 74" aria-hidden="true">
        <polyline points={wave} fill="none" stroke="var(--blue)" strokeWidth="1.2" opacity="0.5" />
        <polyline points={wave} fill="none" stroke="var(--rasp)" strokeWidth="1.6" strokeDasharray="5 4" transform="translate(1.5 1)" />
      </svg>
    ),
  },
]

export default function HowItWorks() {
  return (
    <section className="sec" id="how" aria-labelledby="how-h">
      <div className="vd-wrap">
        <div className="sec-head">
          <h2 id="how-h">From a wiggly line to an equation you can read.</h2>
          <p>videre uses SINDy (sparse identification of nonlinear dynamics): assume the true equation is short, and search for the shortest one that fits.</p>
        </div>
        <ol className="steps" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
          {STEPS.map((s, i) => (
            <li key={s.title} className="vstep">
              <span className="vstep-n" aria-hidden="true">{i + 1}</span>
              <h3>{s.title}</h3>
              <p>{s.body}</p>
              {s.art}
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}
