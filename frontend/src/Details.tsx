import { txId, type Decision } from './data'
import mock from './mock/explanations.json'
import type { Explanation } from './shap'
import ShapChart from './ShapChart'

const explanations = mock as unknown as Record<string, Explanation>

const reasons: Record<string, string> = {
  HIGH_SCORE: 'The score is above the escalation threshold.',
  BORDERLINE: 'The score is in the borderline range.',
  GRAPH_RULE: 'A graph rule was triggered.',
}

export default function Details({ item, onClose }: { item: Decision; onClose: () => void }) {
  const explanation = explanations[String(item.transaction_id)]
  return (
    <dialog ref={(d) => { if (d && !d.open) d.showModal() }} onClose={onClose}>
      <h2>{txId(item.transaction_id)}</h2>
      <p>Score: {item.risk_score.toFixed(3)} ({item.risk_band} risk). Decision: {item.decision}.</p>
      <p>{item.escalation_reason ? reasons[item.escalation_reason] : 'Not escalated.'}</p>
      {item.investigation_deferred && <p>Investigation deferred by budget.</p>}
      {explanation ? <ShapChart explanation={explanation} /> : <p>No explanation prepared for this transaction.</p>}
      <form method="dialog"><button>Close</button></form>
    </dialog>
  )
}
