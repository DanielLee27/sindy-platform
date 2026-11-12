import type { SystemInfo } from '../api'

/** Row of selectable benchmark systems, one tile each (like the index tiles
 *  in the reference design). Shows the true equations of each system. */
export default function SystemTiles({ systems, selected, onSelect, disabled }: {
  systems: SystemInfo[]
  selected: string
  onSelect: (name: string) => void
  disabled: boolean
}) {
  return (
    <div className="tiles" role="radiogroup" aria-label="Benchmark system">
      {systems.map((s) => (
        <button
          key={s.name}
          role="radio"
          aria-checked={s.name === selected}
          aria-label={s.name}
          className={`card tile ${s.name === selected ? 'selected' : ''}`}
          onClick={() => onSelect(s.name)}
          disabled={disabled}
          title={s.description}
        >
          <div className="tile-head">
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
      ))}
    </div>
  )
}
