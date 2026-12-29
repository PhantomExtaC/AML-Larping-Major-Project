import ThemeToggle from './ThemeToggle'
import { lazy, Suspense } from 'react'
import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import { rows, summary, txId, type Decision } from './data'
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
    ['Processed', summary.processed.toLocaleString('en-GB')],
    ['Alerts', summary.alerts],
    ['Escalations', summary.escalations],
    ['Mean latency', `${summary.meanLatency.toFixed(1)} ms`],
    ['P95 latency', `${summary.p95Latency.toFixed(1)} ms`],
  ]
  return (
    <>
      <h1>Overview</h1>
      <p className="sub">Transaction monitoring and risk activity from a saved replay of synthetic data.</p>
      <dl className="stats">
        {cards.map(([label, value]) => (<div key={label}><dt>{label}</dt><dd>{value}</dd></div>))}
      </dl>
      <div className="split">
        <section className="card">
          <h2>Recent alerts</h2>
          <table>
            <thead><tr><th>Transaction</th><th>Score</th><th>Risk</th></tr></thead>
            <tbody>
              {alerts.slice(-6).reverse().map((r) => (
                <tr key={r.transaction_id}>
                  <td>{txId(r.transaction_id)}</td><td>{r.risk_score.toFixed(3)}</td>
                  <td><span className={`badge ${r.risk_band}`}>{r.risk_band}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p><NavLink to="/alerts">View all alerts</NavLink> · <NavLink to="/cases">Open flagged cases</NavLink></p>
        </section>
        <section className="card">
          <h2>Risk distribution</h2>
          {Object.entries(summary.bands).map(([band, n]) => (
            <div className={`risk ${band}`} key={band}>
              <span>{band}</span>
              <div className="meter"><i style={{ width: `${(n / summary.processed) * 100}%` }} /></div>
              <b>{n.toLocaleString('en-GB')} · {((n / summary.processed) * 100).toFixed(1)}%</b>
            </div>
          ))}
        </section>
      </div>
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
      <h1>Live stream <span className="chip">Mock data</span></h1>
      <button onClick={() => setPaused(!paused)}>{paused ? 'Resume' : 'Pause'}</button>
      <DecisionTable items={feed.items} />
    </>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <p className="disclaimer">Synthetic data, simulation sandbox, not for real-world decisions</p>
      <nav>
        <div className="brand">AML Monitoring</div>
        <input type="checkbox" id="menu" />
        <label className="menu" htmlFor="menu">☰ Menu</label>
        <div className="links">
          <h4>Overview</h4>
          <NavLink to="/" end>Overview</NavLink>
          <h4>Monitoring</h4>
          <NavLink to="/stream">Live stream</NavLink>
          <NavLink to="/live">Live demo</NavLink>
          <NavLink to="/alerts">Alerts</NavLink>
          <h4>Investigation</h4>
          <NavLink to="/cases">Flagged cases</NavLink>
          <NavLink to="/graph">Case graph</NavLink>
          <h4>Intelligence</h4>
          <NavLink to="/evaluation">Evaluation</NavLink>
          <NavLink to="/models">Models</NavLink>
          <NavLink to="/importance">Feature importance</NavLink>
          <h4>Tools</h4>
          <NavLink to="/generator">Generator</NavLink>
        </div>
        <ThemeToggle />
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




