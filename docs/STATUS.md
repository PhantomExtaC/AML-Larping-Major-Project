* 2026-12-24 | Johan | J1: Added GraphSAGE v0 handover kit, Drive data pack links, and verified replay\_reference.md
* \- 2026-12-31 | Ansh | A18: Frozen-file CI guard implemented; 7 tests passed, Ruff clean, local guard passed. Hosted verification pending.

* \- 2026-12-31 | Ansh | A2: CI workflow and PR template implemented; 42 backend tests passed, 1 skipped; Ruff passed. Hosted CI and branch protection pending.

- 2026-12-24 | Johan | J1: Added GraphSAGE v0 handover kit, Drive data pack links, and verified replay_reference.md
- 2026-12-31 | Ansh | A16: Tabular validation metrics, calibration and SHAP verified; LightGBM v2 recommended. Activation pending A15; 46 backend tests passed.
- 2026-12-31 | Ansh | A15: Model-specific thresholds implemented; 10000 XGBoost decisions preserved; LightGBM manifest policy verified; 56 tests passed. Replay drift and activation pending.
- 2026-12-28 | Ansh | A1: Repository hygiene fixes B1, B2, B3, B5, B6; API bound to 127.0.0.1; registered pytest data marker; 26 backend tests passed.

- 2026-12-31 | Johan | J2, J8 | Exported verified Styx compatibility pack (10,365-row Parquet sample, 1k SSE captures, OpenAPI 3.1, REST/error samples, currency map; 2.6 MB) to fixtures/styx/ and docs/STYX_EXPORT.md.
- 2027-01-01 | Ansh | A3: IBM and real Styx event sources verified; 10365 Parquet events, 1059 identical single/batch SSE events; 61 backend tests passed, 1 skipped.
- 2027-01-01 | Ansh | A4: SQLite WAL storage, event bus and orchestrator verified; 4000 events received, 3877 decisions persisted, 61 investigations deferred and zero investigation failures; 110 backend tests passed.
- 2027-01-01 | Ansh | A5: REST API, WebSocket, API contract and TypeScript generation verified; 4000 events received, 3877 decisions persisted, zero investigation failures; best-effort WebSocket drops documented; 144 backend and 11 frontend tests passed.
- 2027-01-01 | Ansh | A6: Seven configurable feature and graph rules implemented and benchmarked on 761646 validation transactions; 118/760 positives detected from 88698 candidate alerts; escalation remains disabled due to high false-positive burden; 189 backend tests passed.
