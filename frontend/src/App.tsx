import { lazy, Suspense } from 'react'
import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import { rows, summary, type Decision } from './data'
import DecisionTable from './DecisionTable'
import Generator from './pages/Generator/Generator'
import Evaluation from './Evaluation'
import CasesPage from './cases/CasesPage'
import Models from './Models'
import LivePage from './live/LivePage'
import Importance from './Importance'
import { pushBounded } from './ringBuffer'

const alerts = rows.filter((r) => r.decision === 'alert')

// The graph library is large, so it is downloaded only when the page opens.
const CaseGraph = lazy(() => import('./graph/CaseGraph'))

function Overview() {
  const cards = [
    ['Processed', summary.processed],
    ['Alerts', summary.alerts],
    ['Escalations', summary.escalations],
    ['Mean latency', `${summary.meanLatency.toFixed(1)} ms`],
    ['P95 latency', `${summary.p95Latency.toFixed(1)} ms`],
  ]
  return (
    <>
      <h1>Overview</h1>
      <dl className="stats">
        {cards.map(([label, value]) => (
          <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
        ))}
      </dl>
      <h2>Risk bands</h2>
      {Object.entries(summary.bands).map(([band, count]) => (
        <div className="bar" key={band}>
          <span>{band}</span>
          <meter value={count} max={summary.processed} />
          <span>{count}</span>
        </div>
      ))}
    </>
  )
}

function Stream() {
  const [feed, setFeed] = useState({ next: 0, items: [] as Decision[] })
  const [paused, setPaused] = useState(false)

  useEffect(() => {
    if (paused) return
    const timer = setInterval(() => {
      setFeed((f) =>
        f.next < rows.length ? { next: f.next + 1, items: pushBounded(f.items, rows[f.next]) } : f,
      )
    }, 500)
    return () => clearInterval(timer)
  }, [paused])

  return (
    <>
      <h1>Live stream (mock)</h1>
      <button onClick={() => setPaused(!paused)}>{paused ? 'Resume' : 'Pause'}</button>
      <DecisionTable items={feed.items} />
    </>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <p style={{ position: 'fixed', bottom: 0, left: 0, right: 0, margin: 0, padding: '4px 16px', background: '#0c1f3d', color: '#fff', zIndex: 10 }}>Synthetic data, simulation sandbox, not for real-world decisions</p>
      <nav>
        <NavLink to="/" end>Overview</NavLink>
        <NavLink to="/stream">Live stream</NavLink>
        <NavLink to="/live">Live demo</NavLink>
        <NavLink to="/alerts">Alerts</NavLink>
        <NavLink to="/generator">Generator</NavLink>
        <NavLink to="/evaluation">Evaluation</NavLink>
        <NavLink to="/cases">Flagged cases</NavLink>
        <NavLink to="/graph">Case graph</NavLink>
        <NavLink to="/models">Models</NavLink>
        <NavLink to="/importance">Feature importance</NavLink>
      </nav>
      <main>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/stream" element={<Stream />} />
          <Route path="/importance" element={<Importance />} />
          <Route path="/live" element={<LivePage />} />
          <Route path="/models" element={<Models />} />
          <Route path="/graph" element={<Suspense fallback={<p>Loading graph...</p>}><CaseGraph /></Suspense>} />
          <Route path="/cases" element={<CasesPage />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/generator" element={<Generator />} />
          <Route path="/alerts" element={<><h1>Alerts</h1><DecisionTable items={alerts} /></>} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}

