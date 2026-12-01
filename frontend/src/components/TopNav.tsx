import type { Route } from '../route'

/** Top bar: brand, view tabs, backend status. */
export default function TopNav({ apiOk, route }: { apiOk: boolean | null; route: Route }) {
  const link = (view: Route['view'], label: string) => (
    <a href={`#/${view}`} className={`nav-link ${route.view === view ? 'active' : ''}`}
      aria-current={route.view === view ? 'page' : undefined}>{label}</a>
  )
  return (
    <header className="topnav">
      <a className="brand" href="#/">
        <img src="/favicon.svg" alt="" className="brand-mark" />
        <span className="brand-word">videre</span>
      </a>
      <nav className="nav-links">
        {link('explorer', 'Explorer')}
        {link('compare', 'Compare')}
        {link('history', 'History')}
      </nav>
      <div className="topnav-right muted">
        <span className={`status-dot ${apiOk === null ? '' : apiOk ? 'ok' : 'bad'}`} />
        {apiOk === null ? 'Connecting…' : apiOk ? 'Engine online' : 'Engine offline'}
      </div>
    </header>
  )
}
