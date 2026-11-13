import { useState } from 'react'
import { fmtNum } from '../../format'

/** Coefficient matrix: one row per equation, one column per library term. */
export default function CoefficientTable({ coefficients, library, varNames }: {
  coefficients: number[][]
  library: string[]
  varNames: string[]
}) {
  const [activeOnly, setActiveOnly] = useState(true)
  const cols = library
    .map((term, j) => ({ term, j }))
    .filter(({ j }) => !activeOnly || coefficients.some((row) => row[j] !== 0))

  return (
    <div>
      <label className="check">
        <input type="checkbox" checked={activeOnly} onChange={(e) => setActiveOnly(e.target.checked)} />
        Only terms used by some equation ({cols.length} of {library.length} shown)
      </label>
      <div className="table-wrap">
        <table className="table coef-table">
          <thead>
            <tr>
              <th />
              {cols.map(({ term, j }) => <th key={j} className="num mono">{term}</th>)}
            </tr>
          </thead>
          <tbody>
            {coefficients.map((row, i) => (
              <tr key={i}>
                <td className="mono">d{varNames[i] ?? `x${i}`}/dt</td>
                {cols.map(({ j }) => (
                  <td key={j} className={`num mono ${row[j] === 0 ? 'faint' : ''}`}>
                    {row[j] === 0 ? '0' : fmtNum(row[j], 4)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
