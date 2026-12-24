@'
# Replay Reference Baseline (J1)

- **Date:** 2026-12-24
- **Author:** Johan Fernandes
- **Card:** J1
- **Split:** `validation` (frozen chronological split)
- **Model:** `research/models/baseline/xgboost_f4_v1/`

## Exact Command
```powershell
python scripts/evaluate/ibm_replay.py --split validation --max-events 10000 --warm-start data/processed/hi_small/modeling/splits/train_snapshot.pkl --out results/reports/local_check


Reference Output
events_processed: 10,000
alerts_generated: 10
escalations_triggered: 768
investigations_deferred: 0
pr_auc: 0.36795 (0.368)
precision: 0.4000 | recall: 0.3333 | f1: 0.3636 | precision_at_100: 0.07
mean_latency_ms: 2.87 ms (machine-dependent; original reference was 1.54 ms)
p95_latency_ms: 4.34 ms

Known Baseline Note
Offline-vs-online probability check reports Max absolute probability difference vs offline: 0.20175299 on TX 3560804. This is present in the unmodified baseline and is not a regression introduced by downstream wrappers.
Never pass --allow-test outside the final evaluation run (A3).
'@ | Set-Content -Encoding utf8 docs/experiments/baseline/replay_reference.md



---
