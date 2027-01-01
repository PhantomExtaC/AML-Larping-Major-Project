### Account flagging on a Styx sample (tables/styx_flagging.csv)

| measure | value |
|---|---|
| transactions | 10365 |
| accounts | 2564 |
| flagged_accounts | 41 |
| scenario_accounts | 114 |
| precision | 0.659 |
| recall | 0.237 |

Rules were not tuned on this sample. It was analysed after the fact, not live, and most scenario accounts were missed.
Reproduce: python scripts/graph/evaluate_flagging_styx.py

