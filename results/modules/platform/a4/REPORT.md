# A4 - Storage, event bus and pipeline orchestrator

Date: 2027-01-01
Owner: Ansh
Implementation commit: 45b6143b8123ea10e0c32e9e181f3ecf4f221519

## Implementation

- SQLite WAL storage with run-scoped identifiers.
- Atomic transaction and decision persistence.
- Separate research ground-truth storage.
- Bounded event bus with drop-oldest backpressure.
- Chronological timestamp batching.
- Integration with the A15 model and policy registry.
- First decision persisted and published before graph work.
- Separate investigation results and failures.
- Capacity-aware investigation deferral.
- Styx warm-up handling.

## Final verification

| Metric | IBM | Styx |
|---|---:|---:|
| Received | 2000 | 2000 |
| Warm-up | 0 | 123 |
| Persisted decisions | 2000 | 1877 |
| Alerts | 2 | 0 |
| Escalations | 198 | 77 |
| Deferred | 61 | 0 |
| Completed investigations | 137 | 77 |
| Failed investigations | 0 | 0 |
| Truth records | 0 | 0 |

## Regression tests

- SQLite storage: 9 passed.
- Event bus: 8 passed.
- Orchestrator: 11 passed.
- Full backend: 110 passed, 1 skipped, 1 deselected.
- Ruff checks passed.

## Integration correction

The initial IBM replay recorded 61 queue rejections.
Capacity-aware admission now marks these investigations
as deferred before persisting the initial decision.

The actual Styx export uses WarmUp generation metadata.
The adapter now recognizes that metadata and excludes
warm-up events from scoring and dashboard counters.

## Limitations

- Actual XGBoost scoring was verified with NullScorer
  for graph investigation infrastructure.
- Trained GraphSAGE predictive performance was not evaluated.
- Deferred investigation retry and restart recovery are pending.
- Live SSE ingestion requires later non-blocking integration.
- The frozen feature engine extracts pre-batch features and
  updates its state before returning the feature rows.
- Notification drops were deliberately induced by an idle
  subscriber; no persisted decisions were lost.
- Replay durations are smoke-test measurements, not formal
  throughput benchmarks.
- The final test split was not used.

## Reproduction

python -m scripts.dev.verify_pipeline_a4 --source both --max-events 2000

python -m pytest -q -m "not data"
