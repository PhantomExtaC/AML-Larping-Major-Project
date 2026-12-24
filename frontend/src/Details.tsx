import { txId, type Decision } from './data'

const reasons: Record<string, string> = {
  HIGH_SCORE: 'The score is above the escalation threshold.',
  BORDERLINE: 'The score is in the borderline range.',
  GRAPH_RULE: 'A graph rule was triggered.',
}

export default function Details({ item, onClose }: { item: Decision; onClose: () => void }) {
  return (
    <dialog ref={(d) => { if (d && !d.open) d.showModal() }} onClose={onClose}>
      <h2>{txId(item.transaction_id)}</h2>
      <p>Score: {item.risk_score.toFixed(3)} ({item.risk_band} risk)</p>
      <p>Decision: {item.decision}</p>
      <p>{item.escalation_reason ? reasons[item.escalation_reason] : 'Not escalated.'}</p>
      {item.investigation_deferred && <p>Investigation deferred by budget.</p>}
      <form method="dialog"><button>Close</button></form>
    </dialog>
  )
}
