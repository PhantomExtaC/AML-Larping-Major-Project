import { count, zero } from '../live/counters'

// Counts in a background thread. Each message is a batch of [alert, fraud] pairs.
let counts = zero

self.onmessage = (e: MessageEvent<[boolean, boolean][]>) => {
  for (const [alert, fraud] of e.data) counts = count(counts, alert, fraud)
  self.postMessage(counts)
}
