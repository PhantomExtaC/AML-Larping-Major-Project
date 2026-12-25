import { useState } from 'react'
import { toSteps, type Explanation } from './shap'

export default function ShapChart({ explanation }: { explanation: Explanation }) {
  const [grouped, setGrouped] = useState(true)
  const steps = toSteps(explanation, grouped)
  const points = steps.flatMap((s) => [s.start, s.end])
  const min = Math.min(...points)
  const span = Math.max(...points) - min || 1

  return (
    <section>
      <h3>Why this score (log-odds)</h3>
      <label><input type="checkbox" checked={grouped} onChange={(e) => setGrouped(e.target.checked)} /> Group categories</label>
      <p>Starts at {explanation.base_value.toFixed(2)}, ends at {explanation.margin.toFixed(2)}.</p>
      {steps.map((s) => (
        <div className="step" key={s.label}>
          <span>{s.label}</span>
          <div className="track">
            <i className={s.change > 0 ? 'up' : 'down'} style={{ left: `${((Math.min(s.start, s.end) - min) / span) * 100}%`, width: `${(Math.abs(s.change) / span) * 100}%` }} />
          </div>
          <b>{s.change > 0 ? '+' : ''}{s.change.toFixed(2)}</b>
        </div>
      ))}
      <p className="note">{explanation.metadata.disclaimer}</p>
    </section>
  )
}
