import { Fragment } from 'react'
import type { Equation } from './sindy'

/** Split a library term name into styled pieces: variables italic, functions and digits upright. */
function TermName({ name }: { name: string }) {
  if (name === '1') return null
  const fn = name.match(/^(sin|cos)\((.+)\)$/)
  if (fn) return <span>{fn[1]}(<span className="v">{fn[2]}</span>)</span>
  return <span className="v">{name}</span>
}

function fmt(v: number) {
  const a = Math.abs(v)
  return a >= 100 ? a.toFixed(1) : a.toFixed(2)
}

type Props = {
  equations: Equation[]
  /** true equations: when given, kept terms that are not in the truth are marked as extra, and dropped true terms as missing */
  truth?: Equation[]
  small?: boolean
  /** show discarded library terms in pencil (the hero does; the truth readout doesn't) */
  showOff?: boolean
}

/**
 * Renders equations with the whole candidate library in place. Kept terms read
 * as a normal equation with signs; discarded ones stay in their slot in pencil,
 * so the eye can read either the equation or the menu it was chosen from.
 */
export default function Equations({ equations, truth, small, showOff = true }: Props) {
  return (
    <div className="eqs">
      {equations.map((eq, i) => {
        let first = true
        return (
          <div key={eq.lhs} className={`eq ${small ? 'eq-small' : ''}`}>
            <span className="eq-lhs">{eq.lhs} =</span>
            {eq.terms.map((t) => {
              const inTruth = truth ? (truth[i].terms.find((u) => u.name === t.name)?.coef ?? 0) !== 0 : true
              if (t.coef === 0) {
                if (truth && inTruth) {
                  return <span key={t.name} className="term missing" title="In the true equation, but dropped"><TermName name={t.name} />{t.name === '1' && '1'}</span>
                }
                if (!showOff) return null
                return <span key={t.name} className="term off" aria-hidden="true">{t.name === '1' ? '1' : <TermName name={t.name} />}</span>
              }
              const sign = t.coef < 0 ? '−' : first ? '' : '+'
              const wasFirst = first
              first = false
              return (
                <Fragment key={t.name}>
                  <span className={`term ${inTruth ? 'on' : 'extra'}`} title={inTruth ? undefined : 'Not in the true equation'}>
                    {sign && <span className={wasFirst ? undefined : 'sign'}>{sign}</span>}
                    <span className="vnum">{fmt(t.coef)}</span>{t.name !== '1' && ' '}<TermName name={t.name} />
                  </span>
                </Fragment>
              )
            })}
            {first && <span className="term off">0</span>}
          </div>
        )
      })}
    </div>
  )
}
