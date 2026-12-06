/**
 * Features discussed for videre but not built yet. Status words are honest:
 * "Next" is the planned next project, "Planned" is agreed but unscheduled,
 * "Exploring" is a known limitation that may or may not be lifted.
 */
type Status = 'next' | 'planned' | 'exploring'

const LABEL: Record<Status, string> = { next: 'Next', planned: 'Planned', exploring: 'Exploring' }

const ITEMS: { status: Status; title: string; body: string; lead?: boolean }[] = [
  {
    status: 'planned',
    lead: true,
    title: 'Neural ODEs as a third family',
    body: 'A black-box neural model next to SINDy and PySR, to show what readable equations give up and what they gain.',
  },
  {
    status: 'planned',
    title: 'Harder, more realistic data',
    body: 'Benchmarks with outliers, uneven time steps and several trajectories per dataset, plus PySR searching with sines, cosines and division.',
  },
  {
    status: 'planned',
    title: 'videre online',
    body: 'Hosted, with sign-in, so nothing needs installing.',
  },
  {
    status: 'planned',
    title: 'Saved fits, parallel runs',
    body: 'Explorer fits kept in History like comparison runs, several comparisons running at once, and a running job that survives a page reload.',
  },
  {
    status: 'exploring',
    title: 'Beyond ordinary differential equations',
    body: 'Systems driven by control inputs, systems that change over time, and spatial systems described by PDEs.',
  },
]

export default function Roadmap() {
  return (
    <section className="sec" id="next" aria-labelledby="next-h">
      <div className="vd-wrap">
        <div className="sec-head">
          <h2 id="next-h">Coming next.</h2>
          <p>Nothing below is built yet.</p>
        </div>
        <div className="road">
          {ITEMS.map((it) => (
            <article key={it.title} className={`road-item ${it.lead ? 'lead' : ''}`}>
              <span className={`badge ${it.status}`}>{LABEL[it.status]}</span>
              <h3>{it.title}</h3>
              <p>{it.body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  )
}
