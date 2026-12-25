import { useSyncExternalStore } from 'react'

// One Demo/Analyst setting shared by every page.
let demo = true
const listeners = new Set<() => void>()

export const getDemo = () => demo
export function setDemo(value: boolean) {
  demo = value
  listeners.forEach((l) => l())
}
const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => { listeners.delete(l) }
}

export const useDemo = () => [useSyncExternalStore(subscribe, getDemo), setDemo] as const
