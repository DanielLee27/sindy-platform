import { useEffect, useState, type MouseEvent } from 'react'
import Benchmarks from './Benchmarks'
import Hero from './Hero'
import HowItWorks from './HowItWorks'
import Playground from './Playground'
import Roadmap from './Roadmap'
import './landing.css'

/** The front page at #/. In-page links use ids, so they scroll without touching the hash router. */
export default function Landing() {
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    document.title = 'videre: see the equations behind your data'
    document.documentElement.dataset.surface = 'landing'
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      delete document.documentElement.dataset.surface
      window.removeEventListener('scroll', onScroll)
    }
  }, [])

  // #how etc. would be read as a route by the hash router, so scroll by hand
  const jump = (id: string) => (e: MouseEvent) => {
    e.preventDefault()
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    document.getElementById(id)?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
  }

  return (
    <div className="vd">
      <nav className={`vd-nav ${scrolled ? 'scrolled' : ''}`} aria-label="Main">
        <div className="vd-wrap">
          <a className="wordmark" href="#/" aria-label="videre, home">videre</a>
          <div className="vd-nav-links">
            <a href="#try" onClick={jump('try')}>Try it</a>
            <a href="#how" onClick={jump('how')}>How it works</a>
            <a href="#models" onClick={jump('models')} className="opt">Models</a>
            <a href="#next" onClick={jump('next')} className="opt">Coming next</a>
          </div>
          <a className="vbtn vbtn-ink vbtn-small" href="#/explorer">Open the app</a>
        </div>
      </nav>

      <Hero />
      <main>
        <Playground />
        <HowItWorks />
        <Benchmarks />
        <Roadmap />
      </main>

      <footer className="closer">
        <div className="vd-wrap">
          <div className="closer-grid">
            <div>
              <h2>Run it on your own data.</h2>
              <p>
                The full app has three views. Explorer fits one model, shows every detail and advises
                which method to use. Compare runs every model on a grid of benchmark systems and noise
                levels, or on a CSV of your own. History keeps every run.
              </p>
              <div className="hero-actions">
                <a className="vbtn vbtn-ink" href="#/explorer">Open the Explorer</a>
                <a className="vbtn vbtn-line" href="#/compare">Run a comparison</a>
              </div>
            </div>
            <div>
              <p style={{ marginTop: 0, marginBottom: 12 }}>Running locally? Build the app once, then one command serves everything:</p>
              <pre className="cmd"><span className="c"># once, in frontend/</span>{'\n'}npm install && npm run build{'\n\n'}<span className="c"># from the project root, then open localhost:8000</span>{'\n'}.venv\Scripts\python -m uvicorn backend.main:app --port 8000</pre>
            </div>
          </div>
          <div className="foot">
            <span><span className="m" style={{ fontSize: 19 }}>videre</span>, Latin for “to see”.</span>
            <nav aria-label="App views">
              <a href="#/explorer">Explorer</a>
              <a href="#/compare">Compare</a>
              <a href="#/history">History</a>
              <a href="/docs">API docs</a>
            </nav>
          </div>
        </div>
      </footer>
    </div>
  )
}
