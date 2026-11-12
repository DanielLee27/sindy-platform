import { useEffect, useState } from 'react'
import { api, type Options } from './api'
import TopNav from './components/TopNav'
import ComparisonView from './views/ComparisonView'

export default function App() {
  const [options, setOptions] = useState<Options | null>(null)
  const [apiOk, setApiOk] = useState<boolean | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.options()
      .then((o) => { setOptions(o); setApiOk(true) })
      .catch((e: Error) => { setApiOk(false); setError(e.message) })
  }, [])

  return (
    <div className="app">
      <TopNav apiOk={apiOk} />
      <main className="page">
        <div className="page-head">
          <span className="breadcrumb">Engine</span>
          <h1>Model comparison</h1>
        </div>
        {options && <ComparisonView options={options} />}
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
