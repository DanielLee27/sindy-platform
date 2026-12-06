import { useState } from 'react'
import { explorerApi, type CsvPeek } from '../api'
import { guessTimeColumn } from './explorer/form'

export interface OwnCsv { name: string; text: string; peek: CsvPeek; timeCol: string | null; dt: number }

const MAX_CHARS = 20_000_000  // CsvComparisonRequest.csv in backend/schemas.py

/** Compare on your own data: pick a CSV instead of the benchmark systems. */
export default function OwnData({ value, onChange, disabled }: {
  value: OwnCsv | null
  onChange: (v: OwnCsv | null) => void
  disabled: boolean
}) {
  const [error, setError] = useState<string | null>(null)
  const [reading, setReading] = useState(false)

  const onFile = async (file: File | undefined) => {
    setError(null)
    if (!file) return
    if (file.size > MAX_CHARS) { setError(`File is ${(file.size / 1e6).toFixed(1)} MB; the limit is ${MAX_CHARS / 1e6} MB.`); return }
    setReading(true)
    try {
      const text = await file.text()
      const peek = await explorerApi.peekCsv(text)
      onChange({ name: file.name, text, peek, timeCol: guessTimeColumn(peek.columns), dt: 0.01 })
    } catch (e) {
      setError((e as Error).message)
      onChange(null)
    } finally {
      setReading(false)
    }
  }

  const nonNumeric = value?.peek.columns.filter((c, i) => !value.peek.numeric[i] && c !== value.timeCol) ?? []

  return (
    <div className="card card-pad own-data">
      <div className="own-data-row">
        <span className="label">Or your own data</span>
        {!value && (
          <input type="file" accept=".csv,text/csv" className="file-input" aria-label="CSV file to compare models on"
            disabled={disabled || reading} onChange={(e) => onFile(e.target.files?.[0])} />
        )}
        {reading && <span className="faint">Reading…</span>}
        {value && (
          <>
            <span><span className="mono">{value.name}</span>: {value.peek.n_rows.toLocaleString()} rows × {value.peek.columns.length} columns</span>
            <label className="own-data-field">
              <span className="field-label">Time column</span>
              <select className="select select-compact" value={value.timeCol ?? ''} disabled={disabled}
                onChange={(e) => onChange({ ...value, timeCol: e.target.value || null })}>
                <option value="">(none)</option>
                {value.peek.columns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            {!value.timeCol && (
              <label className="own-data-field" title="No time column, so time is rebuilt as 0, dt, 2dt, …">
                <span className="field-label">Sampling interval dt</span>
                <input type="number" className="input own-data-dt" min={0} step="any" value={value.dt} disabled={disabled}
                  onChange={(e) => onChange({ ...value, dt: Number(e.target.value) })} />
              </label>
            )}
            <button className="btn btn-small" disabled={disabled} onClick={() => onChange(null)}>Use benchmark systems</button>
          </>
        )}
      </div>
      {!value && !error && (
        <p className="faint settings-note">
          A CSV with one column per variable, plus an optional time column. Models are fitted to the first 80% and
          forecast the rest; scores that need the true equations stay blank.
        </p>
      )}
      {error && <div className="error-box">{error}</div>}
      {nonNumeric.length > 0 && (
        <p className="warn-text settings-note">Not numeric: {nonNumeric.join(', ')}. Remove these columns or pick one as the time column.</p>
      )}
    </div>
  )
}
