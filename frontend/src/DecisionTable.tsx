import Details from './Details'
import { useState } from 'react'
import { txId, type Decision } from './data'

export default function DecisionTable({ items }: { items: Decision[] }) {
  const [search, setSearch] = useState('')
  const [open, setOpen] = useState<Decision | null>(null)
  const [band, setBand] = useState('all')
  const shown = items.filter(
    (r) => txId(r.transaction_id).includes(search.trim().toUpperCase()) && (band === 'all' || r.risk_band === band),
  )

  return (
    <>
      {open && <Details item={open} onClose={() => setOpen(null)} />}<div className="filters">
        <input aria-label="Search transaction ID" placeholder="Search transaction ID" value={search} onChange={(e) => setSearch(e.target.value)} />
        <select aria-label="Risk band" value={band} onChange={(e) => setBand(e.target.value)}>
          {['all', 'low', 'medium', 'high', 'critical'].map((b) => (
            <option key={b} value={b}>{b === 'all' ? 'All risk bands' : b}</option>
          ))}
        </select>
      </div>
      {shown.length === 0 ? (
        <p>No matching transactions.</p>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr><th>Transaction</th><th>Score</th><th>Risk</th><th>Decision</th><th>Escalation</th></tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.transaction_id}>
                  <td><button className="link" onClick={() => setOpen(r)}>{txId(r.transaction_id)}</button></td>
                  <td>{r.risk_score.toFixed(3)}</td>
                  <td><span className={`badge ${r.risk_band}`}>{r.risk_band}</span></td>
                  <td>{r.decision}</td>
                  <td>{r.escalation_reason ?? '-'}{r.investigation_deferred && ' (deferred by budget)'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  )
}

