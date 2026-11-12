/** Top bar: brand, view tabs, backend status. Only "Compare" exists so far. */
export default function TopNav({ apiOk }: { apiOk: boolean | null }) {
  return (
    <header className="topnav">
      <div className="brand">
        <img src="/favicon.svg" alt="" className="brand-mark" />
        SINDy Platform
      </div>
      <nav className="nav-links">
        <button className="nav-link active">Compare</button>
        <button className="nav-link" disabled>Explorer<span className="nav-soon">soon</span></button>
        <button className="nav-link" disabled>History<span className="nav-soon">soon</span></button>
      </nav>
      <div className="topnav-right muted">
        <span className={`status-dot ${apiOk === null ? '' : apiOk ? 'ok' : 'bad'}`} />
        {apiOk === null ? 'Connecting…' : apiOk ? 'Engine online' : 'Engine offline'}
      </div>
    </header>
  )
}
