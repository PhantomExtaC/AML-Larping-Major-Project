import { useState } from 'react'
import { next, type Action, type State } from './state'

const actions: Action[] = ['create', 'start', 'pause', 'stop']

export default function Generator() {
  const [state, setState] = useState<State>('idle')
  const [seed, setSeed] = useState('42')
  const [prevalence, setPrevalence] = useState('0.1')
  const [rate, setRate] = useState('5')
  const [log, setLog] = useState<string[]>([])

  const seedOk = /^\d+$/.test(seed)
  const prevalenceOk = prevalence !== '' && Number(prevalence) >= 0 && Number(prevalence) <= 100
  const locked = state !== 'idle' && state !== 'stopped'

  const run = (action: Action) => {
    const target = next(state, action)
    if (!target) return
    setState(target)
    setLog([`${action}: seed ${seed}, prevalence ${prevalence}%, ${rate} per second`, ...log].slice(0, 8))
  }

  return (
    <>
      <h1>Generator</h1>
      <p className="note">Not connected: commands are only listed below until the backend exists.</p>
      <div className="filters">
        <label>Seed <input value={seed} disabled={locked} onChange={(e) => setSeed(e.target.value)} /></label>
        <label>Fraud prevalence (%) <input value={prevalence} disabled={locked} onChange={(e) => setPrevalence(e.target.value)} /></label>
        <label>Rate{' '}
          <select value={rate} onChange={(e) => setRate(e.target.value)}>
            <option value="5">Readable: 5 per second</option>
            <option value="50">Demo: 50 per second</option>
            <option value="2000">Stress: 2000 per second</option>
          </select>
        </label>
      </div>
      {!seedOk && <p className="note">Seed must be a whole number.</p>}
      {!prevalenceOk && <p className="note">Prevalence must be from 0 to 100.</p>}
      <div className="filters">
        {actions.map((a) => (
          <button key={a} disabled={!next(state, a) || !seedOk || !prevalenceOk} onClick={() => run(a)}>{a}</button>
        ))}
      </div>
      <p>Status: <b>{state}</b></p>
      <ul>{log.map((line, i) => (<li key={log.length - i}>{line}</li>))}</ul>
    </>
  )
}
