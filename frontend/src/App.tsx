import TopNav from './components/TopNav'

export default function App() {
  return (
    <div className="app">
      <TopNav apiOk={null} />
      <main className="page">
        <div className="page-head">
          <span className="breadcrumb">Engine</span>
          <h1>Model comparison</h1>
        </div>
        <section className="card empty">
          The comparison view goes here.
        </section>
      </main>
    </div>
  )
}
