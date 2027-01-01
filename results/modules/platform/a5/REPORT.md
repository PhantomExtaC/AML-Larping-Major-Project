# A5 - REST API and WebSocket verification

Date: 2027-01-01
Owner: Ansh
Implementation commit: 8fb95e924a8c218ed5d2045c3b083dc012fbaa13

## Implementation

- Paginated SQLite transaction and alert queries.
- REST endpoints for transactions, alerts and investigations.
- Background replay lifecycle and operational metrics.
- WebSocket streaming with subscriber isolation and cleanup.
- Explicit operational response schemas and truth isolation.
- API documentation and WebSocket contract snapshot tests.
- TypeScript types generated from FastAPI OpenAPI.

## Verification configuration

- 2,000 events per source.
- IBM AML HI-Small validation and Styx compatibility export.
- XGBoost f4_v1 with model-specific fallback thresholds.
- NullScorer for graph infrastructure verification.
- FastAPI in-process REST and WebSocket test client.
- 144 backend tests passed, 1 skipped, 1 deselected.
- 11 frontend tests passed across 8 files.
- Backend Ruff and frontend production build passed.

## Replay results

| Metric | IBM | Styx |
|---|---:|---:|
| Received | 2000 | 2000 |
| Warm-up | 0 | 123 |
| Scored | 2000 | 1877 |
| Alerts | 2 | 0 |
| Escalated | 198 | 77 |
| Deferred | 62 | 0 |
| Investigations completed | 136 | 77 |
| Investigations failed | 0 | 0 |
| Persisted decisions | 2000 | 1877 |
| REST transactions | 2000 | 1877 |
| REST alerts | 2 | 0 |
| Published notifications | 2141 | 1957 |
| WebSocket notifications received | 365 | 1026 |
| WebSocket scoring notifications | 261 | 988 |
| Dropped notifications | 1776 | 931 |
| Ground truth records | 0 | 0 |

## Acceptance

- Both replay sessions completed.
- All 3,877 scored decisions persisted and returned through REST.
- All 213 admitted investigations completed.
- 62 investigations deferred correctly.
- No investigation failures.
- Received WebSocket scores matched persisted scores.
- Published messages reconciled with delivered and dropped messages.
- No ground-truth labels exposed in operational responses.
- All WebSocket subscribers removed after disconnection.

## Limitations

- WebSocket delivery is best-effort, not lossless.
- Unpaced burst replay produced substantial notification drops.
- Both IBM alert notifications were dropped during this run,
  but both alerts were available through REST and SQLite.
- Dashboard alert reconciliation and throughput require later work.
- One replay per application lifetime.
- No automatic resume or authenticated production access.
- GraphSAGE inference was not evaluated; NullScorer was used.
- Styx model generalization requires separate evaluation.
- Timings include API verification overhead and are not
  standalone scoring throughput benchmarks.
- The pinned OpenAPI generator is in maintenance mode.
- Existing frontend chunk-size warning remains non-blocking.

## Reproduction

```powershell
python -m scripts.dev.verify_api_a5 --source both --max-events 2000
python -m pytest -q -m "not data"
python -m ruff check backend
npm --prefix frontend test -- --run
npm --prefix frontend run build
```
