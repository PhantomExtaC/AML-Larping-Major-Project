import { expect, test } from 'vitest'
import { count, zero } from './counters'

test('counts caught, false and missed fraud', () => {
  let c = count(zero, true, true)
  c = count(c, true, false)
  c = count(c, false, true)

  expect(c).toEqual({ processed: 3, fraud: 2, alerts: 2, tp: 1, fp: 1, fn: 1 })
})
