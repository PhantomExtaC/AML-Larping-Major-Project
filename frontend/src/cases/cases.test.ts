import { expect, test } from 'vitest'
import { applyReport, type Case } from './cases'

test('report_ready updates only its own case', () => {
  const cases: Case[] = [1, 2].map((n) => ({ case_id: `c-${n}`, tx: n, status: 'graph_running', flagged: [] }))
  const next = applyReport(cases, {
    kind: 'report_ready', case_id: 'c-2', report_id: 'r', flagged_accounts: [{ account: 'A', reason_codes: ['cycle'] }],
  })

  expect(next.map((c) => c.status)).toEqual(['graph_running', 'report_ready'])
  expect(next[1].flagged[0].account).toBe('A')
})
