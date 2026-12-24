// Temporary types for the fields used here. Replace with Ansh's generated types.
export type TxScored = { kind: 'tx_scored'; tx_id: string; score: number; band: 'pass' | 'escalate' | 'alert' }
export type TxTruth = { kind: 'tx_truth'; tx_id: string; is_fraud: boolean }
export type Row = { tx_id: string; scored?: TxScored; truth?: TxTruth }

/** Joins messages by tx_id. New transactions go on top; updates stay in place. */
export function addMessage(rows: Row[], msg: TxScored | TxTruth, limit = 10): Row[] {
  const part = msg.kind === 'tx_scored' ? { scored: msg } : { truth: msg }
  if (rows.some((r) => r.tx_id === msg.tx_id)) {
    return rows.map((r) => (r.tx_id === msg.tx_id ? { ...r, ...part } : r))
  }
  return [{ tx_id: msg.tx_id, ...part }, ...rows].slice(0, limit)
}
