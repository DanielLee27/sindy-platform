import type { Route } from '../route'

/** Top bar: brand, view tabs, backend status. */
export default function TopNav({ apiOk, route }: { apiOk: boolean | null; route: Route }) {
  const link = (view: Route['view'], label: string) => (
    <a href={`#/${view}`} className={`nav-link ${route.view === view ? 'active' : ''}`}
      aria-current={route.view === view ? 'page' : undefined}>{label}</a>
  )
  return (
    <header className="topnav">
      <a className="brand" href="#/compare">
        <img src="/favicon.svg" alt="" className="brand-mark" />
        SINDy Platform
      </a>
      <nav className="nav-links">
        {link('compare', 'Compare')}
        {link('history', 'History')}
        <span className="nav-link disabled" aria-disabled="true">Explorer<span className="nav-soon">soon</span></span>
      </nav>
      <div className="topnav-right muted">
        <span className={`status-dot ${apiOk === null ? '' : apiOk ? 'ok' : 'bad'}`} />
        {apiOk === null ? 'Connecting…' : apiOk ? 'Engine online' : 'Engine offline'}
      </div>
    </header>
  )
}
