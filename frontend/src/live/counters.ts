export type Counts = { processed: number; fraud: number; alerts: number; tp: number; fp: number; fn: number }
export const zero: Counts = { processed: 0, fraud: 0, alerts: 0, tp: 0, fp: 0, fn: 0 }

export function count(c: Counts, alert: boolean, fraud: boolean): Counts {
  return {
    processed: c.processed + 1,
    fraud: c.fraud + Number(fraud),
    alerts: c.alerts + Number(alert),
    tp: c.tp + Number(alert && fraud),
    fp: c.fp + Number(alert && !fraud),
    fn: c.fn + Number(!alert && fraud),
  }
}
