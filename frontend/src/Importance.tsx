import data from './mock/importance.json'

export default function Importance() {
  const max = data.items[0].value
  return (
    <>
      <h1>Feature importance</h1>
      <p>Average effect on the score (log-odds) across a validation sample. Top 15 features.</p>
      <div className="card">{data.items.map((i) => (
        <div className="step" key={i.label}>
          <span>{i.label}</span>
          <div className="track"><i className="down" style={{ width: `${(i.value / max) * 100}%` }} /></div>
          <b>{i.value.toFixed(2)}</b>
        </div>
      ))}
      </div><p className="note">{data.disclaimer}</p>
    </>
  )
}

