import data from './mock/evaluation.json'
import cal from './mock/calibration.json'

export default function Evaluation() {
  const m = data.metrics
  const cards = [
    ['PR-AUC', m.pr_auc], ['Precision', m.precision], ['Recall', m.recall],
    ['F1', m.f1], ['Precision at 100', m.precision_at_100],
  ] as const
  return (
    <>
      <h1>Evaluation</h1>
      <p>Saved replay of {data.events_processed.toLocaleString('en-GB')} {data.split} transactions. Synthetic data.</p>
      <dl className="stats">
        {cards.map(([label, value]) => (<div key={label}><dt>{label}</dt><dd>{value.toFixed(3)}</dd></div>))}
      </dl>
      <p>{data.alerts_generated} alerts and {data.escalations_triggered} escalations.</p>
      <h2>Calibration (XGBoost)</h2>
      <p>Brier score {cal.raw} raw, {cal.calibrated} calibrated. Lower is better. Later half of validation.</p>
      <div className="scroll">
        <table>
          <thead><tr><th>Estimate range</th><th>Rows</th><th>Mean estimate</th><th>Observed fraud rate</th></tr></thead>
          <tbody>
            {cal.bins.map((b) => (
              <tr key={b.range}><td>{b.range}</td><td>{b.rows.toLocaleString('en-GB')}</td><td>{b.estimate.toFixed(4)}</td><td>{b.observed.toFixed(4)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">May be optimistic: validation was also used for early stopping.</p>
    </>
  )
}
