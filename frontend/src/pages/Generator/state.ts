export type State = 'idle' | 'created' | 'running' | 'paused' | 'stopped'
export type Action = 'create' | 'start' | 'pause' | 'stop'

const allowed: Record<State, Partial<Record<Action, State>>> = {
  idle: { create: 'created' },
  created: { start: 'running', stop: 'stopped' },
  running: { pause: 'paused', stop: 'stopped' },
  paused: { start: 'running', stop: 'stopped' },
  stopped: { create: 'created' },
}

export const next = (state: State, action: Action) => allowed[state][action]
