import { useState } from 'react'
import { rows, txId } from '../data'
import mock from '../mock/explanations.json'
import type { Explanation } from '../shap'
import ShapChart from '../ShapChart'
import { applyReport, type Case } from './cases'

const explanations = mock as unknown as Record<string, Explanation>
const start: Case[] = rows
  .filter((r) => r.decision === 'alert')
  .map((r, i) => ({ case_id: `c-${String(i + 1).padStart(4, '0')}`, tx: r.transaction_id, status: 'graph_running', flagged: [] }))

export default function CasesPage() {
  const [cases, setCases] = useState(start)
  const [id, setId] = useState(start[0]?.case_id)
  const open = cases.find((c) => c.case_id === id)
  if (!open) return <p>No flagged cases yet.</p>
  const explanation = explanations[String(open.tx)]
  const ready = open.status === 'report_ready'

  return (
    <>
      <h1>Flagged cases</h1>
      <div className="filters">
        <select aria-label="Case" value={id} onChange={(e) => setId(e.target.value)}>
          {cases.map((c) => (<option key={c.case_id} value={c.case_id}>{c.case_id} · {txId(c.tx)} · {c.status}</option>))}
        </select>
        <button onClick={() => setCases(applyReport(cases, {
          kind: 'report_ready', case_id: open.case_id, report_id: 'sample',
          flagged_accounts: [{ account: 'ACC-SAMPLE', reason_codes: ['sample_reason'] }],
        }))}>Simulate report ready</button>
      </div>
      <div className="evidence">
        <div>{explanation ? <ShapChart explanation={explanation} /> : <p>No explanation prepared.</p>}</div>
        <section>
          <h3>Graph evidence</h3>
          <p>{ready ? 'Sample only. No graph service is connected.' : 'Investigation running.'}</p>
          <h3>Rule trace</h3>
          {open.flagged.length === 0 ? <p>No rule results yet.</p> : (
            <ul>{open.flagged.map((f) => (<li key={f.account}>{f.account}: {f.reason_codes.join(', ')}</li>))}</ul>
          )}
          <h3>Limitations</h3>
          <ul>
            <li>The data is synthetic.</li>
            <li>Model scores are uncalibrated and are not probabilities of wrongdoing.</li>
            <li>Explanations show model behaviour, not cause or proof.</li>
          </ul>
        </section>
      </div>
    </>
  )
}
