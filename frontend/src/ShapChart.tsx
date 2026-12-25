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
      {!!explanation.reason_codes?.length && (
        <>
          <h3>Main reasons</h3>
          <ul>{explanation.reason_codes.map((c) => (<li key={c.code}>{c.text}</li>))}</ul>
        </>
      )}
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
      <details>
        <summary>Raw SHAP values</summary>
        <ul>
          {[...explanation.top_positive, ...explanation.top_negative].map((c) => (
            <li key={c.feature_name}>{c.feature_name}: {c.shap_value.toFixed(4)}</li>
          ))}
        </ul>
      </details>
      <p className="note">{explanation.metadata.disclaimer}</p>
    </section>
  )
}
