import { useState } from 'react'
import { explorerApi, type ExplorerData, type LearnedAdvice, type MethodPick, type Recommendation } from '../../api'

const VERDICT_CLASS: Record<MethodPick['verdict'], string> = {
  recommended: 'ok',
  'worth trying': 'maybe',
  'not recommended': 'no',
  'not enough data': 'no',
  unavailable: 'no',
}

const pct = (p: number) => `${Math.round(p * 100)}%`

/** "Learned from … Checked on …": the test scores stored with the model, so
 * the numbers always match the model in use. The held-out systems are
 * quoted when the model has them: the hybrid was chosen on the training
 * systems, so its leave-one-system-out scores there flatter it. */
function LearnedFootnote({ learned }: { learned: Extract<LearnedAdvice, { available: true }> }) {
  const ev = learned.holdout ?? learned.evaluation
  if (!ev) return null
  const s = ev.strategies
  const hyb = s[ev.hybrid], rules = s['rules recommender'], clf = s['classifier (unseen systems)']
  if (!hyb || !rules) return null
  const vsRules = ev.hybrid_vs?.find((r) => r['hybrid vs'] === 'rules recommender' && r.score === 'wrong equations')
  const safer = vsRules?.['shown?'] === 'yes' && vsRules.difference < 0
  const hitsMore = hyb['picks the winner'] > rules['picks the winner'] + 0.05
  return (
    <p className="faint table-note">
      Learned model: a random forest trained on {learned.n_datasets} datasets from {learned.n_systems} known
      systems. {learned.holdout
        ? `Checked on ${ev.n_systems} further systems that nothing here was built on (${ev.n_datasets} datasets)`
        : 'Tested on systems it had never seen'}, following the hybrid gave wrong equations{' '}
      {pct(hyb['wrong equations'])} of the time (the rules alone {pct(rules['wrong equations'])}
      {clf && <>, the learned model alone {pct(clf['wrong equations'])}</>}).{' '}
      {safer
        ? 'That is safer than the rules alone, and the difference held up when the test systems were resampled.'
        : 'Against the rules alone that difference did not hold up when the test systems were resampled.'}
      {hitsMore && <> Where the hybrid gains is naming the exact winner: {pct(hyb['picks the winner'])} of
        datasets, against {pct(rules['picks the winner'])} for the rules.</>}
      {' '}PySR is not in its training data.
    </p>
  )
}

function showValue(v: unknown) {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toPrecision(3))
  if (Array.isArray(v)) return v.length ? v.join(', ') : 'none'
  return String(v)
}

/**
 * Advice for the current data (POST /api/explorer/recommend): the rules'
 * ranking (which method to try and which SINDy library to use, each with its
 * reason) and, beside it, the learned model's chance per method and the
 * hybrid pick (the learned model's favourite among the rules' top 3).
 * Where the two disagree, both are shown. Read-only: it explains, the user decides.
 */
export default function AdvicePanel({ data, dataKey }: { data: ExplorerData | null; dataKey: string | null }) {
  const [rec, setRec] = useState<Recommendation | null>(null)
  const [recKey, setRecKey] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState<string | null>(null)
  const learned = rec?.learned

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
          reasons for and against, next to a model trained on past runs. No ground truth.
        </p>
      )}
      {error && <div className="error-box">{error}</div>}
      {rec && (
        <>
          {recKey !== dataKey && <div className="banner warn" role="status">The data changed since this advice. Ask again to update it.</div>}
          <p className="advice-summary">{rec.summary}</p>
          <div className={`learned-box ${learned?.available && learned.hybrid_pick && learned.classifier_pick !== learned.rules_top ? 'differs' : ''}`}>
            {learned?.available ? (
              <>
                <div className="learned-head">
                  <span className="learned-label">Hybrid pick</span>
                  <b>{learned.hybrid_pick ?? 'none'}</b>
                  {learned.hybrid_pick && learned.classifier_pick !== learned.rules_top && (
                    <span className="verdict maybe">rules and learned model disagree</span>
                  )}
                </div>
                <p>{learned.note}</p>
              </>
            ) : (
              <p className="faint">{learned?.note ?? 'No learned model.'}</p>
            )}
          </div>
          <div className="advice-cols faint" aria-hidden="true">
            <span>Rules' ranking</span>
            {learned?.available && <span className="learned-chance">learned: chance to win</span>}
            <span className="verdict-slot">rules' verdict</span>
          </div>
          <ol className="advice-picks">
            {rec.picks.map((p) => (
              <li key={p.model}>
                <button className="advice-row" aria-expanded={open === p.model}
                  onClick={() => setOpen(open === p.model ? null : p.model)}>
                  <span className="advice-model">
                    {p.model}
                    {learned?.available && learned.hybrid_pick === p.model && <span className="hybrid-tag">hybrid pick</span>}
                  </span>
                  {learned?.available && (
                    <span className="learned-chance"
                      title={p.model in learned.probabilities ? 'Chance this method wins, according to the learned model' : 'Not in the learned model’s training data'}>
                      {p.model in learned.probabilities ? pct(learned.probabilities[p.model]) : '–'}
                    </span>
                  )}
                  <span className="verdict-slot"><span className={`verdict ${VERDICT_CLASS[p.verdict]}`}>{p.verdict}</span></span>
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
          {learned?.available && <LearnedFootnote learned={learned} />}
          <p className="faint table-note">
            To run the suggested library here, pick "SINDy (suggested)" as the model. To test the
            advice, run SINDy-suggested and the other methods side by side in Compare.
          </p>
        </>
      )}
    </section>
  )
}
