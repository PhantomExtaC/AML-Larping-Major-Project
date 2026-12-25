import data from './mock/evaluation.json'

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
    </>
  )
}
