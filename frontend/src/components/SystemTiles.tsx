import type { SystemInfo } from '../api'

/** Row of benchmark systems, one tile each (like the index tiles in the
 *  reference design), showing each system's true equations. Several can be
 *  selected: every selected system is part of the comparison grid. */
export default function SystemTiles({ systems, selected, onToggle, disabled }: {
  systems: SystemInfo[]
  selected: string[]
  onToggle: (name: string) => void
  disabled: boolean
}) {
  return (
    <div className="tiles" role="group" aria-label="Benchmark systems">
      {systems.map((s) => {
        const on = selected.includes(s.name)
        return (
          <button
            key={s.name}
            role="checkbox"
            aria-checked={on}
            aria-label={s.name}
            className={`card tile ${on ? 'selected' : ''}`}
            onClick={() => onToggle(s.name)}
            disabled={disabled}
            title={s.description}
          >
            <div className="tile-head">
              <span className="tile-check" aria-hidden="true">{on ? '✓' : ''}</span>
              <span className="tile-name">{s.name}</span>
              <span className="pill">{s.var_names.length}D</span>
            </div>
            <div className="tile-eqs mono">
              {s.var_names.map((v, i) => (
                <div key={v} className="eq-line">
                  <span className="faint">d{v}/dt =</span> {s.true_equations[i]}
                </div>
              ))}
            </div>
          </button>
        )
      })}
    </div>
  )
}
