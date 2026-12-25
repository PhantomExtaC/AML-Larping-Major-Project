export type Contribution = { feature_name: string; feature_value: number | string; shap_value: number }
export type Explanation = {
  base_value: number
  margin: number
  top_positive: Contribution[]
  top_negative: Contribution[]
  grouped_categorical: Record<string, number>
  metadata: { disclaimer: string }
  reason_codes?: { code: string; text: string }[]
}
export type Step = { label: string; change: number; start: number; end: number }

const GROUPS = ['Payment format:', 'Payment currency:', 'Receiving currency:']

export function toSteps(e: Explanation, grouped: boolean): Step[] {
  let items = [...e.top_positive, ...e.top_negative].map((c) => ({
    label: `${c.feature_name} = ${typeof c.feature_value === 'number' ? +c.feature_value.toFixed(2) : c.feature_value}`,
    change: c.shap_value,
  }))
  if (grouped) {
    items = items.filter((i) => !GROUPS.some((g) => i.label.startsWith(g)))
    for (const [key, change] of Object.entries(e.grouped_categorical)) {
      const text = key.replaceAll('_', ' ')
      items.push({ label: text.charAt(0).toUpperCase() + text.slice(1), change })
    }
  }
  items.sort((a, b) => Math.abs(b.change) - Math.abs(a.change))
  const other = e.margin - e.base_value - items.reduce((sum, i) => sum + i.change, 0)
  items.push({ label: 'All other features', change: other })

  let total = e.base_value
  return items.map((i) => {
    const start = total
    total += i.change
    return { ...i, start, end: total }
  })
}
