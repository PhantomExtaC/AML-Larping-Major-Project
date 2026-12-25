import { expect, test } from 'vitest'
import { addMessage, type Row } from './buffer'

const truth = (tx_id: string) => ({ kind: 'tx_truth' as const, tx_id, is_fraud: false })

test('joins the decision to its transaction without moving the row', () => {
  let rows: Row[] = addMessage(addMessage([], truth('a')), truth('b'))
  rows = addMessage(rows, { kind: 'tx_scored', tx_id: 'a', score: 0.2, band: 'pass' })

  expect(rows.map((r) => r.tx_id)).toEqual(['b', 'a'])
  expect(rows[1].scored?.score).toBe(0.2)
  expect(rows[0].scored).toBeUndefined()
})

test('keeps only the newest rows', () => {
  const rows = ['a', 'b', 'c'].reduce((all, id) => addMessage(all, truth(id), 2), [] as Row[])
  expect(rows.map((r) => r.tx_id)).toEqual(['c', 'b'])
})
