import { parseNum, type Range } from './fields'

/** Labelled number box; shows the range error under it. */
export default function NumField({ label, value, onChange, range = {}, step, help, disabled, mono }: {
  label: string
  value: string
  onChange: (text: string) => void
  range?: Range
  step?: number
  help?: string
  disabled?: boolean
  /** monospace label (parameter and variable names) */
  mono?: boolean
}) {
  const { error } = parseNum(value, range)
  return (
    <label className="field" title={help}>
      <span className={`field-label ${mono ? 'mono' : ''}`}>{label}</span>
      <input className={`input mono ${error ? 'invalid' : ''}`} type="number" inputMode="decimal"
        value={value} step={step ?? 'any'} min={range.min} max={range.max} disabled={disabled}
        aria-invalid={!!error} onChange={(e) => onChange(e.target.value)} />
      {error && <span className="field-error">{error}</span>}
    </label>
  )
}
