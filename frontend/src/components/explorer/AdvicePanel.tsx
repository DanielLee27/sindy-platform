import { useState } from 'react'
import { explorerApi, type ExplorerData, type MethodPick, type Recommendation } from '../../api'

const VERDICT_CLASS: Record<MethodPick['verdict'], string> = {
  recommended: 'ok',
  'worth trying': 'maybe',
  'not recommended': 'no',
  'not enough data': 'no',
  unavailable: 'no',
}

function showValue(v: unknown) {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toPrecision(3))
  if (Array.isArray(v)) return v.length ? v.join(', ') : 'none'
  return String(v)
}

/**
 * Rules-based advice for the current data (POST /api/explorer/recommend):
 * which method to try and which SINDy library to use, each with its reason.
 * Read-only: it explains, the user decides.
 */
export default function AdvicePanel({ data, dataKey }: { data: ExplorerData | null; dataKey: string | null }) {
  const [rec, setRec] = useState<Recommendation | null>(null)
  const [recKey, setRecKey] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState<string | null>(null)

  const ask = async () => {
    if (!data) return
    setBusy(true); setError(null)
    try {
      setRec(await explorerApi.recommend(data)); setRecKey(dataKey); setOpen(null)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card card-pad advice">
      <div className="chart-head">
        <div className="card-title" style={{ margin: 0 }}>Which method should I use?</div>
        <button className="btn" onClick={ask} disabled={!data || busy}>
          {busy ? 'Reading the data…' : rec ? 'Ask again' : 'Get advice for this data'}
        </button>
      </div>
      {!rec && !error && (
        <p className="faint metric-desc">
          Measures the data (noise, sampling, how well each library fits) and ranks every method with
          reasons for and against. Rules only, no ground truth.
        </p>
      )}
      {error && <div className="error-box">{error}</div>}
      {rec && (
        <>
          {recKey !== dataKey && <div className="banner warn" role="status">The data changed since this advice. Ask again to update it.</div>}
          <p className="advice-summary">{rec.summary}</p>
          <ol className="advice-picks">
            {rec.picks.map((p) => (
              <li key={p.model}>
                <button className="advice-row" aria-expanded={open === p.model}
                  onClick={() => setOpen(open === p.model ? null : p.model)}>
                  <span className="advice-model">{p.model}</span>
                  <span className={`verdict ${VERDICT_CLASS[p.verdict]}`}>{p.verdict}</span>
                </button>
                {open === p.model && (
                  <div className="advice-reasons">
                    {p.reasons_for.map((r) => <p key={r}><b className="for">For</b> {r}</p>)}
                    {p.reasons_against.map((r) => <p key={r}><b className="against">Against</b> {r}</p>)}
                    {p.model === 'SINDy-suggested' && (
                      <table className="advice-choices">
                        <tbody>
                          {rec.suggestion.choices.map((c) => (
                            <tr key={c.setting}>
                              <th scope="row">{c.setting.replace(/_/g, ' ')}</th>
                              <td className="mono">{showValue(c.value)}</td>
                              <td>{c.reason}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ol>
          <p className="faint table-note">
            To run the suggested library here, pick "SINDy (suggested)" as the model. To test the
            advice, run SINDy-suggested and the other methods side by side in Compare.
          </p>
        </>
      )}
    </section>
  )
}
