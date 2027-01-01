# Account flagging on the Styx sample

Rule version graph-flags-v1. Sample: 10365 transactions, 2564 accounts, synthetic.
The whole sample is examined afterwards (not live). Thresholds were set before this run and not tuned on it.

- Flagged accounts: 41
- Accounts in injected scenarios: 114 (4.4% of all accounts)
- Precision: 0.659
- Recall: 0.237

| Scenario | Typology | Accounts | Flagged | Missed |
|---|---|---|---|---|
| SCN-000001 | TYP-FUNNEL-001 | 24 | 5 | 19 |
| SCN-000002 | TYP-LAYER-001 | 18 | 6 | 12 |
| SCN-000003 | TYP-FUNNEL-001 | 15 | 4 | 11 |
| SCN-000004 | TYP-RAPID-001 | 16 | 1 | 15 |
| SCN-000005 | TYP-RAPID-001 | 13 | 3 | 10 |
| SCN-000006 | TYP-LAYER-001 | 28 | 15 | 13 |
| SCN-000007 | TYP-SMURF-001 | 4 | 0 | 4 |
| SCN-000008 | TYP-RAPID-001 | 15 | 4 | 11 |

| Reason | Accounts flagged | Of them in a scenario |
|---|---|---|
| cycle | 4 | 3 |
| fan_in | 5 | 5 |
| fan_out | 6 | 6 |
| rapid_pass_through | 34 | 21 |

Missed accounts are those with none of the four patterns.
One small sample, so these figures should not be generalised.
