import { expect, test } from 'vitest'
import { toSteps, type Explanation } from './shap'

const example: Explanation = {
  base_value: -2,
  margin: 1,
  top_positive: [{ feature_name: 'Payment format: ACH', feature_value: 1, shap_value: 2 }],
  top_negative: [],
  grouped_categorical: { 'payment_format (ACH)': 2.5 },
  metadata: { disclaimer: 'x' },
}

test('grouping replaces one-hot rows and still ends at the margin', () => {
  const steps = toSteps(example, true)
  expect(steps.map((s) => s.label)).toEqual(['Payment format (ACH)', 'All other features'])
  expect(steps.at(-1)!.end).toBeCloseTo(1)
})

test('ungrouped view keeps the one-hot row', () => {
  expect(toSteps(example, false)[0].label).toBe('Payment format: ACH = 1')
})
