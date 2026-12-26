import { useEffect, useRef, useState } from 'react'
import { rows as mock, txId } from '../data'
import { addMessage, type Row, type TxScored, type TxTruth } from './buffer'
import { zero, type Counts } from './counters'
import { useDemo } from '../state/mode'
import FrameMeter from './FrameMeter'
import { flagged, pick, type Pinned } from './interesting'

// PRETEND feed: the fraud flags are made up. Replace with the mock server (A9).
function pretend(i: number): [TxTruth, TxScored] {
  const r = mock[i % mock.length]
  const tx_id = `${txId(r.transaction_id)}-${Math.floor(i / mock.length)}`
  const band = r.decision === 'alert' ? 'alert' : r.escalation_reason ? 'escalate' : 'pass'
  const is_fraud = (band === 'alert' && i % 2 === 0) || i % 97 === 0
  return [{ kind: 'tx_truth', tx_id, is_fraud }, { kind: 'tx_scored', tx_id, score: r.risk_score, band }]
}

export default function LivePage() {
  const [demo, setDemo] = useDemo()
  const worker = useRef<Worker | null>(null)
  const [counts, setCounts] = useState<Counts>(zero)

  useEffect(() => {
    const w = new Worker(new URL('../workers/metrics.ts', import.meta.url), { type: 'module' })
    w.onmessage = (e: MessageEvent<Counts>) => setCounts(e.data)
    worker.current = w
    return () => w.terminate()
  }, [])
  const [rate, setRate] = useState(5)
  const [focus, setFocus] = useState(false)
  const [open, setOpen] = useState<Row | null>(null)
  const [view, setView] = useState({ rows: [] as Row[], pinned: [] as Pinned[], now: 0 })
  const state = useRef({ next: 0, due: 0, rows: [] as Row[], pinned: [] as Pinned[] })
  const paused = useRef(false)
  const [file] = useState(() => new URLSearchParams(window.location.search).get('replay'))
  const feed = useRef<ReturnType<typeof pretend>[] | null>(file ? [] : null)

  useEffect(() => {
    if (!file) return
    fetch(file)
      .then((r) => r.text())
      .then((text) => { feed.current = text.trim().split('\n').map((line) => JSON.parse(line)) })
      .catch(() => alert('Could not load the replay file'))
  }, [file])

  useEffect(() => {
    // Screen updates 4 times a second, however fast messages arrive.
    const timer = setInterval(() => {
      const s = state.current
      const now = Date.now()
      const batch: [boolean, boolean][] = []
      for (s.due += rate / 4; s.due >= 1; s.due -= 1) {
        const item = feed.current ? feed.current[s.next] : pretend(s.next)
        if (!item) { s.due = 0; break }
        s.next++
        const [truth, scored] = item
        s.rows = addMessage(addMessage(s.rows, truth), scored)
        batch.push([scored.band === 'alert', truth.is_fraud])
        const row = { tx_id: truth.tx_id, truth, scored }
        if (flagged(row, true)) s.pinned.push({ row, until: now + 3000 })
      }
      worker.current?.postMessage(batch)
      s.pinned = s.pinned.filter((p) => p.until > now).slice(-200)
      if (!paused.current) setView({ rows: s.rows, pinned: [...s.pinned], now })
    }, 250)
    return () => clearInterval(timer)
  }, [rate])

  const c = counts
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
      <h1>Live demo <span className="chip">Pretend data</span></h1>
      {open && (
        <dialog ref={(d) => { if (d && !d.open) d.showModal() }} onClose={() => setOpen(null)}>
          <h2>{open.tx_id}</h2>
          <p>Score: {open.scored?.score.toFixed(3) ?? 'in flight'}</p>
          <p>Decision: {open.scored?.band ?? 'in flight'}</p>
          {demo && <p>Pretend truth: {open.truth?.is_fraud ? 'FRAUD' : 'NORMAL'}</p>}
          <form method="dialog"><button>Close</button></form>
        </dialog>
      )}
      {demo && <p className="truth-banner">SYNTHETIC GROUND TRUTH, EVALUATION ONLY</p>}
      <div className="filters">
        <select aria-label="Mode" value={demo ? 'demo' : 'analyst'} onChange={(e) => setDemo(e.target.value === 'demo')}>
          <option value="demo">Demo mode</option>
          <option value="analyst">Analyst mode</option>
        </select>
        <select aria-label="Speed" value={rate} onChange={(e) => setRate(Number(e.target.value))}>
          <option value={5}>Readable: 5 per second</option>
          <option value={50}>Demo: 50 per second</option>
          <option value={2000}>Stress: 2000 per second</option>
        </select>
      </div>
      <FrameMeter />
      <dl className="stats">
        {stats.map(([label, value]) => (<div key={label}><dt>{label}</dt><dd>{value}</dd></div>))}
      </dl>
      <h2>10 transactions (hover to pause)</h2>
      <label><input type="checkbox" checked={focus} onChange={(e) => setFocus(e.target.checked)} /> Important first</label>
      <div className="scroll" onMouseEnter={() => (paused.current = true)} onMouseLeave={() => (paused.current = false)}>
        <table>
          <thead><tr><th>Transaction</th>{demo && <th>Truth</th>}<th>Score</th><th>Decision</th>{demo && <th>Result</th>}</tr></thead>
          <tbody>
            {(focus ? pick(view.rows, view.pinned, demo, view.now) : view.rows).map((r) => (
              <tr key={r.tx_id}>
                <td><button className="link" onClick={() => setOpen(r)}>{r.tx_id}</button></td>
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


