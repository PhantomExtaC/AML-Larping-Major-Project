import { useEffect, useRef, useState } from 'react'
import { rows as mock, txId } from '../data'
import { addMessage, type Row, type TxScored, type TxTruth } from './buffer'
import { count, zero, type Counts } from './counters'

// PRETEND feed: the fraud flags are made up. Replace with the mock server (A9).
function pretend(i: number): [TxTruth, TxScored] {
  const r = mock[i % mock.length]
  const tx_id = `${txId(r.transaction_id)}-${Math.floor(i / mock.length)}`
  const band = r.decision === 'alert' ? 'alert' : r.escalation_reason ? 'escalate' : 'pass'
  const is_fraud = (band === 'alert' && i % 2 === 0) || i % 97 === 0
  return [{ kind: 'tx_truth', tx_id, is_fraud }, { kind: 'tx_scored', tx_id, score: r.risk_score, band }]
}

export default function LivePage() {
  const [demo, setDemo] = useState(true)
  const [rate, setRate] = useState(5)
  const [view, setView] = useState<{ rows: Row[]; counts: Counts }>({ rows: [], counts: zero })
  const state = useRef({ next: 0, due: 0, rows: [] as Row[], counts: zero })
  const paused = useRef(false)

  useEffect(() => {
    // Screen updates 4 times a second, however fast messages arrive.
    const timer = setInterval(() => {
      const s = state.current
      for (s.due += rate / 4; s.due >= 1; s.due -= 1) {
        const [truth, scored] = pretend(s.next++)
        s.rows = addMessage(addMessage(s.rows, truth), scored)
        s.counts = count(s.counts, scored.band === 'alert', truth.is_fraud)
      }
      if (!paused.current) setView({ rows: s.rows, counts: s.counts })
    }, 250)
    return () => clearInterval(timer)
  }, [rate])

  const c = view.counts
  const stats = demo
    ? [['Processed', c.processed], ['Fraud', c.fraud], ['Alerts', c.alerts], ['Caught (TP)', c.tp], ['False (FP)', c.fp], ['Missed (FN)', c.fn]]
    : [['Processed', c.processed], ['Alerts', c.alerts]]

  const result = (r: Row) => {
    const alert = r.scored?.band === 'alert'
    if (alert) return r.truth?.is_fraud ? 'TP' : 'FP'
    return r.truth?.is_fraud ? 'FN' : 'NORMAL'
  }

  return (
    <>
      <h1>Live (pretend data)</h1>
      {demo && <p className="truth-banner">SYNTHETIC GROUND TRUTH, EVALUATION ONLY</p>}
      <div className="filters">
        <select aria-label="Mode" value={demo ? 'demo' : 'analyst'} onChange={(e) => setDemo(e.target.value === 'demo')}>
          <option value="demo">Demo mode</option>
          <option value="analyst">Analyst mode</option>
        </select>
        <select aria-label="Speed" value={rate} onChange={(e) => setRate(Number(e.target.value))}>
          <option value={5}>Readable: 5 per second</option>
          <option value={50}>Demo: 50 per second</option>
        </select>
      </div>
      <dl className="stats">
        {stats.map(([label, value]) => (<div key={label}><dt>{label}</dt><dd>{value}</dd></div>))}
      </dl>
      <h2>Latest 10 (hover to pause)</h2>
      <div className="scroll" onMouseEnter={() => (paused.current = true)} onMouseLeave={() => (paused.current = false)}>
        <table>
          <thead><tr><th>Transaction</th>{demo && <th>Truth</th>}<th>Score</th><th>Decision</th>{demo && <th>Result</th>}</tr></thead>
          <tbody>
            {view.rows.map((r) => (
              <tr key={r.tx_id}>
                <td>{r.tx_id}</td>
                {demo && <td><span className={`badge ${r.truth?.is_fraud ? 'high' : ''}`}>{r.truth?.is_fraud ? 'FRAUD' : 'NORMAL'}</span></td>}
                <td>{r.scored?.score.toFixed(3) ?? 'in flight'}</td>
                <td>{r.scored?.band ?? 'in flight'}</td>
                {demo && <td>{r.scored ? result(r) : '-'}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
