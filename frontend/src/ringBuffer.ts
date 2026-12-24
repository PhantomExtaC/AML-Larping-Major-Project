export function pushBounded<T>(buffer: T[], item: T, limit = 500): T[] {
  return [item, ...buffer].slice(0, limit)
}
