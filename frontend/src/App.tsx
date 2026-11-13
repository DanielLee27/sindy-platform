import { useEffect, useState } from 'react'
import { api, type Options } from './api'
import TopNav from './components/TopNav'
import { useRoute } from './route'
import ComparisonView from './views/ComparisonView'
import ExplorerView from './views/ExplorerView'
import HistoryView from './views/HistoryView'

const TITLES = { explorer: 'Explorer', compare: 'Model comparison', history: 'Run history' }

export default function App() {
  const route = useRoute()
  const [options, setOptions] = useState<Options | null>(null)
  const [apiOk, setApiOk] = useState<boolean | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.options()
      .then((o) => { setOptions(o); setApiOk(true) })
      .catch((e: Error) => { setApiOk(false); setError(e.message) })
  }, [])

  useEffect(() => { document.title = `${TITLES[route.view]} · SINDy Platform` }, [route.view])

  return (
    <div className="app">
      <TopNav apiOk={apiOk} route={route} />
      <main className="page">
        <div className="page-head">
          <span className="breadcrumb">{route.view === 'explorer' ? 'Single fit' : 'Engine'}</span>
          <h1>{TITLES[route.view]}</h1>
        </div>
        {options && route.view === 'compare' && (
          // key: opening another batch from History remounts with fresh state
          <ComparisonView key={route.param ?? 'new'} options={options} openBatch={route.param} />
        )}
        {options && route.view === 'history' && <HistoryView options={options} />}
        {/* Explorer has its own options (the pipeline registries), so it only needs the API up */}
        {apiOk && route.view === 'explorer' && <ExplorerView />}
        {!options && !error && <div className="card empty">Loading systems and models…</div>}
        {error && (
          <div className="error-box">
            Could not reach the backend ({error}). Start it from the project root with
            <pre className="mono">.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000</pre>
          </div>
        )}
      </main>
    </div>
  )
}
