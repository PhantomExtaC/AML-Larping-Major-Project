import { expect, test } from 'vitest'
import { pick, type Pinned } from './interesting'
import type { Row } from './buffer'

const row = (tx_id: string, band: 'pass' | 'alert', is_fraud = false): Row => ({
  tx_id,
  scored: { kind: 'tx_scored', tx_id, score: 0, band },
  truth: { kind: 'tx_truth', tx_id, is_fraud },
})
const pinned: Pinned[] = [{ row: row('alert', 'alert'), until: 3000 }, { row: row('hidden', 'pass', true), until: 3000 }]

test('pins flagged rows for a while, then lets them go', () => {
  const latest = [row('new', 'pass')]
  expect(pick(latest, pinned, true, 1000).map((r) => r.tx_id)).toEqual(['hidden', 'alert', 'new'])
  expect(pick(latest, pinned, true, 4000).map((r) => r.tx_id)).toEqual(['new'])
})

test('analyst mode ignores the fraud flag', () => {
  expect(pick([], pinned, false, 1000).map((r) => r.tx_id)).toEqual(['alert'])
})
