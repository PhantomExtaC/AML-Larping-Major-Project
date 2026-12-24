import type { Row } from './buffer'

export type Pinned = { row: Row; until: number }

// Analyst mode must not use the fraud flag, not even to choose which rows to show.
export const flagged = (row: Row, demo: boolean) =>
  row.scored?.band !== 'pass' || (demo && !!row.truth?.is_fraud)

export function pick(latest: Row[], pinned: Pinned[], demo: boolean, now: number, limit = 10): Row[] {
  const keep = pinned
    .filter((p) => p.until > now && flagged(p.row, demo))
    .map((p) => p.row)
    .reverse()
    .slice(0, limit)
  const rest = latest.filter((r) => !keep.some((k) => k.tx_id === r.tx_id))
  return [...keep, ...rest.slice(0, limit - keep.length)]
}
