import { useState } from 'react'
import { explorerApi, type ExplorerOptions } from '../../api'
import { guessTimeColumn, withModel, withSystem, type ExplorerForm } from './form'
import NumField from './NumField'

/** Left-hand settings panel: 1. data, 2. preprocessing, 3. model, Fit. */
export default function ExplorerSettings({ opts, form, setForm, busy, canFit, errors, onFit }: {
  opts: ExplorerOptions
  form: ExplorerForm
  setForm: (f: ExplorerForm) => void
  busy: boolean
  canFit: boolean
  errors: string[]
  onFit: () => void
}) {
  const [csvError, setCsvError] = useState<string | null>(null)
  const [reading, setReading] = useState(false)
  const set = (patch: Partial<ExplorerForm>) => setForm({ ...form, ...patch })
  const system = opts.systems.find((s) => s.name === form.system)
  const model = opts.models.find((m) => m.name === form.model)

  const onFile = async (file: File | undefined) => {
    setCsvError(null)
    if (!file) return
    if (file.size > opts.max_csv_chars) {
      setCsvError(`File is ${(file.size / 1e6).toFixed(1)} MB; the limit is ${opts.max_csv_chars / 1e6} MB.`)
      return
    }
    setReading(true)
    try {
      const text = await file.text()
      const peek = await explorerApi.peekCsv(text)
      setForm({ ...form, csvName: file.name, csvText: text, peek, timeCol: guessTimeColumn(peek.columns) })
    } catch (e) {
      setCsvError((e as Error).message)
      setForm({ ...form, csvName: null, csvText: null, peek: null, timeCol: null })
    } finally {
      setReading(false)
    }
  }

  const nonNumeric = form.peek?.columns.filter((c, i) => !form.peek!.numeric[i] && c !== form.timeCol) ?? []

  return (
    <aside className="card card-pad settings">
      <section>
        <h3 className="settings-h"><span className="step">1</span>Data</h3>
        <div className="segmented full" role="tablist" aria-label="Data source">
          {(['demo', 'csv'] as const).map((s) => (
            <button key={s} role="tab" aria-selected={form.source === s} className={form.source === s ? 'on' : ''}
              disabled={busy} onClick={() => set({ source: s })}>
              {s === 'demo' ? 'Demo system' : 'Upload CSV'}
            </button>
          ))}
        </div>

        {form.source === 'demo' && system && (
          <>
            <label className="field">
              <span className="field-label">System</span>
              <select className="select input" value={form.system} disabled={busy}
                onChange={(e) => setForm(withSystem(opts, form, e.target.value))}>
                {opts.systems.map((s) => <option key={s.name}>{s.name}</option>)}
              </select>
            </label>
            <p className="faint settings-note">{system.description}</p>

            <details className="disclosure">
              <summary>System parameters</summary>
              <div className="field-grid">
                {Object.keys(system.params).map((p) => (
                  <NumField key={p} label={p} mono value={form.sysParams[p] ?? ''} disabled={busy}
                    onChange={(v) => set({ sysParams: { ...form.sysParams, [p]: v } })} />
                ))}
              </div>
            </details>

            <div className="field-grid">
              <NumField label="Noise (std)" value={form.noise} step={0.01} disabled={busy}
                range={{ min: opts.limits.noise[0], max: opts.limits.noise[1] }}
                help="Std of the Gaussian noise added to the simulation (absolute, in the variables' units)."
                onChange={(v) => set({ noise: v })} />
              <NumField label="Duration" value={form.tEnd} step={1} disabled={busy}
                range={{ min: opts.limits.t_end[0], max: opts.limits.t_end[1] }}
                help={`Simulated time span; sampled every ${system.dt}.`}
                onChange={(v) => set({ tEnd: v })} />
              <NumField label="Noise seed" value={form.seed} step={1} disabled={busy}
                range={{ min: opts.limits.seed[0], max: opts.limits.seed[1], int: true }}
                onChange={(v) => set({ seed: v })} />
            </div>
          </>
        )}

        {form.source === 'csv' && (
          <>
            <label className="field">
              <span className="field-label">CSV file</span>
              <input type="file" accept=".csv,text/csv" className="file-input" disabled={busy || reading}
                onChange={(e) => onFile(e.target.files?.[0])} />
            </label>
            <p className="faint settings-note">One column per variable, plus an optional time column.</p>
            {reading && <p className="faint settings-note">Reading…</p>}
            {csvError && <div className="error-box">{csvError}</div>}
            {form.peek && (
              <>
                <p className="settings-note">
                  <span className="mono">{form.csvName}</span>: {form.peek.n_rows.toLocaleString()} rows ×{' '}
                  {form.peek.columns.length} columns
                </p>
                <label className="field">
                  <span className="field-label">Time column</span>
                  <select className="select input" value={form.timeCol ?? ''} disabled={busy}
                    onChange={(e) => set({ timeCol: e.target.value || null })}>
                    <option value="">(none)</option>
                    {form.peek.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </label>
                {!form.timeCol && (
                  <NumField label="Sampling interval dt" value={form.dt} disabled={busy}
                    range={{ min: 0, exclusiveMin: true }}
                    help="No time column, so time is rebuilt as 0, dt, 2dt, …"
                    onChange={(v) => set({ dt: v })} />
                )}
                {nonNumeric.length > 0 && (
                  <p className="warn-text settings-note">
                    Not numeric: {nonNumeric.join(', ')}. Remove these columns or pick one as the time column.
                  </p>
                )}
              </>
            )}
          </>
        )}
      </section>

      <section>
        <h3 className="settings-h"><span className="step">2</span>Preprocessing</h3>
        <label className="check" title="Off by default: scaling each variable separately rescales the nonlinear library terms inconsistently, which distorts STLSQ's pruning, and the equations come out in scaled units.">
          <input type="checkbox" checked={form.scale} disabled={busy} onChange={(e) => set({ scale: e.target.checked })} />
          Z-score scale variables
        </label>
        <span className="field-label">Derivative method</span>
        <div className="segmented full">
          {opts.deriv_methods.map((d) => (
            <button key={d.key} className={form.deriv === d.key ? 'on' : ''} aria-pressed={form.deriv === d.key}
              title={d.help} disabled={busy} onClick={() => set({ deriv: d.key })}>
              {d.key === 'finite_difference' ? 'Finite diff.' : 'Smoothed'}
            </button>
          ))}
        </div>
        <p className="faint settings-note">{opts.deriv_methods.find((d) => d.key === form.deriv)?.help}</p>
      </section>

      <section>
        <h3 className="settings-h"><span className="step">3</span>Model</h3>
        <div className="segmented full">
          {opts.models.map((m) => (
            <button key={m.name} className={form.model === m.name ? 'on' : ''} aria-pressed={form.model === m.name}
              disabled={busy} title={m.description} onClick={() => setForm(withModel(opts, form, m.name))}>
              {m.name.replace(/^SINDy \((.*)\)$/, '$1')}
            </button>
          ))}
        </div>
        {model && <p className="faint settings-note">{model.description}</p>}
        <div className="field-grid">
          {model && Object.entries(model.params).map(([k, p]) => (
            <NumField key={`${model.name}:${k}`} label={k} mono value={form.modelParams[k] ?? ''} step={p.step}
              help={p.help} disabled={busy} range={{ min: p.min, max: p.max, int: p.kind === 'int' }}
              onChange={(v) => set({ modelParams: { ...form.modelParams, [k]: v } })} />
          ))}
        </div>
      </section>

      <button className="btn btn-primary btn-block" disabled={!canFit || busy} onClick={onFit}
        title={errors.length ? errors.join('\n') : undefined}>
        {busy ? 'Fitting…' : 'Fit model'}
      </button>
      {errors.length > 0 && (
        <p className={`settings-note ${form.source === 'csv' && !form.csvText ? 'faint' : 'field-error'}`}>
          {form.source === 'csv' && !form.csvText ? 'Choose a CSV file to fit.' : `Fix: ${errors.join(' · ')}`}
        </p>
      )}
    </aside>
  )
}
