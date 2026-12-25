import mock from './mock/data.json'

export type Decision = {
  transaction_id: number
  risk_score: number
  risk_band: string
  decision: string
  escalation_reason: string | null
  investigation_deferred: boolean
}

export const summary = mock.summary
export const rows: Decision[] = mock.rows
export const txId = (id: number) => `TX-${String(id).padStart(12, '0')}`
