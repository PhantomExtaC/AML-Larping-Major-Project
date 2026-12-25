export type Flagged = { account: string; reason_codes: string[] }
export type Case = { case_id: string; tx: number; status: 'graph_running' | 'report_ready'; flagged: Flagged[] }
export type ReportReady = { kind: 'report_ready'; case_id: string; report_id: string; flagged_accounts: Flagged[] }

export function applyReport(cases: Case[], msg: ReportReady): Case[] {
  return cases.map((c) =>
    c.case_id === msg.case_id ? { ...c, status: 'report_ready', flagged: msg.flagged_accounts } : c,
  )
}
