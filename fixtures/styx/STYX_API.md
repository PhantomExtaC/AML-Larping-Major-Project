# STYX PROTOCOL — HTTP REST & SSE Streaming API Specification (`styx-stream`, `styx-api`)

**Status:** Approved v1 (Phase 11 — `P11.1`)  
**Scope:** Multi-simulation REST contract (`/api/v1`), RFC 9457 error model, idempotency semantics, simulation lifecycle state machine, Server-Sent Events (SSE) framing & `Last-Event-ID` resume, backpressure & slow-consumer policy, event-time speed pacing (`D15`), model-facing vs. research-facing separation & authorization (`D05`, `D17`), OpenAPI 3.1 generation strategy, and API versioning policy.

---

## 1. Architectural Boundaries & Non-Negotiable Guarantees

1. **Crate Isolation (`Rule 4`, `D05`, `D17`):**
   - `styx-stream` depends **only** on `styx-core` (and async runtime primitives). It has **zero** dependency on `styx-generator` or `styx-fraud`.
   - `styx-stream` exposes two distinct, compile-time-separated handle types: `ModelStreamHandle` (carries only `styx_core::transaction::Transaction` — zero ground-truth fields) and `ResearchStreamHandle` (carries `(Transaction, TransactionTruth)` plus `ScenarioLifecycleEvent`, constructed **only** when research mode is explicitly enabled).
   - `styx-api` (Axum `0.8`, `/{id}` path syntax, `D16`) is a leaf binary/library orchestrating `styx-core`, `styx-data`, `styx-generator`, `styx-fraud`, `styx-typologies`, `styx-stream`, and `styx-validation`.
2. **Safe-by-Default Deployment (`D17`):**
   - Binds to loopback **`127.0.0.1:8080`** by default. Binding to a non-loopback address (`0.0.0.0` or external interface) without configured bearer tokens fails fast at startup unless `--allow-insecure-remote` is explicitly passed.
   - Research-facing endpoints (`/stream/research`, `/scenarios`, `/scenarios/{scenario_id}/abort`) are **disabled by default** (`enable_research_stream = false` / `STYX_ENABLE_RESEARCH_STREAM=false`) and return **`403 Forbidden`** (`urn:styx:problem:research-stream-disabled`).
3. **Exact Money & Opaque IDs (`D06`, `D07`, `D14`):**
   - Monetary amounts are always integer minor units + ISO/registered currency code (`{ "minor_units": 125050, "currency": "USD" }`), never JSON floating-point numbers.
   - All identifiers are opaque canonical strings (`sim_<hex16>`, `TX-000000000001`, `ACC-00000001`, `BNK-000001`, `SCN-000001`).
4. **Strict Deserialization & Capacity Protection:**
   - Every JSON request body uses `#[serde(deny_unknown_fields)]` so typos return `422 Unprocessable Entity` rather than being silently ignored.
   - Concurrent active simulations are bounded by `max_concurrent_simulations` (default `4`); creating another when at capacity returns `503 Service Unavailable` (`urn:styx:problem:capacity-exceeded`).

---

## 2. Original Spec / Appendix G Route Mapping Table

Every capability from Appendix G is mapped to a clean, simulation-scoped `/api/v1` resource:

| Original Spec / Appendix G Capability | Styx `/api/v1` Route | Method | Auth / Gate | Notes & Improvements Over Appendix G |
|---|---|---|---|---|
| Health / liveness probe | `/health` | `GET` | Public | Unversioned liveness & server capacity summary |
| Build & API version info | `/api/v1/version` | `GET` | Public | Reports crate version, git commit, API version, research-mode flag |
| OpenAPI 3.1 specification | `/api/v1/openapi.json` | `GET` | Public | Generated via `utoipa` + `utoipa-axum` |
| List available fitted profiles | `/api/v1/profiles` | `GET` | Model / Research | Scans configured `profiles_dir`; returns profile hashes & metadata |
| List / inspect typology KB | `/api/v1/typologies`, `/api/v1/typologies/{typology_id}`, `/api/v1/templates` | `GET` | Model / Research | Exposes validated KB version, `kb_hash`, typologies, and templates |
| Create / configure simulation | `/api/v1/simulations` | `POST` | Control | Decouples config validation & seed pinning from stream start; supports `Idempotency-Key` |
| List all simulations | `/api/v1/simulations` | `GET` | Model / Research | Paginated summary of all managed simulations |
| Get simulation status | `/api/v1/simulations/{id}` | `GET` | Model / Research | State, seeds, clock position, counters, speed factor, subscriber count |
| Delete terminal simulation | `/api/v1/simulations/{id}` | `DELETE` | Control | Reclaims memory; rejects `running` / `paused` with `409 Conflict` |
| Start simulation | `/api/v1/simulations/{id}/start` | `POST` | Control | `created -> running`; supports `Idempotency-Key` |
| Pause simulation | `/api/v1/simulations/{id}/pause` | `POST` | Control | `running -> paused` (pause-safe generator & scheduler state) |
| Resume simulation | `/api/v1/simulations/{id}/resume` | `POST` | Control | `paused -> running` (re-anchors event-time pacer cleanly) |
| Stop simulation | `/api/v1/simulations/{id}/stop` | `POST` | Control | `created \| running \| paused -> stopped` (terminal) |
| Change simulation speed factor | `/api/v1/simulations/{id}/speed` | `PATCH` | Control | Updates `speed_factor` (`null` = unthrottled `"max"`, or `> 0.0`); naturally idempotent |
| Inject ad-hoc scenario (Mode 4) | `/api/v1/simulations/{id}/scenarios` | `POST` | **Research (`D17`)** | Triggers live/scheduled template injection; supports `Idempotency-Key` |
| List scenario records | `/api/v1/simulations/{id}/scenarios` | `GET` | **Research (`D17`)** | Returns per-scenario provenance (`ScenarioRecord`s) |
| Abort in-flight scenario | `/api/v1/simulations/{id}/scenarios/{scenario_id}/abort` | `POST` | **Research (`D17`)** | Transitions scenario to `aborted(researcher_cancelled)` |
| Model-facing transaction stream | `/api/v1/simulations/{id}/stream/transactions` | `GET` (SSE) | Model-safe (`D05`) | Features-only `TransactionDto` batches/events; zero truth fields |
| Research-facing truth stream | `/api/v1/simulations/{id}/stream/research` | `GET` (SSE) | **Research (`D17`)** | Features + `TransactionTruth` + `scenario_event`; disabled (`403`) by default |
| Live aggregated metrics (`D18`) | `/api/v1/simulations/{id}/metrics` | `GET` | Model-safe | Server-side rolling throughput, amount quantiles, format shares; truth counters omitted unless research mode + research scope |
| Bounded graph subgraph (`D18`) | `/api/v1/simulations/{id}/graph` | `GET` | Model-safe | Ego-net or top-degree subgraph capped by `?max_nodes=300&max_edges=1000` with explicit `truncated` flag |
| Export Parquet + manifest | `/api/v1/simulations/{id}/export` | `POST` | Control | Triggers deterministic Parquet + `simulation_manifest.json` export job |
| Poll export job status | `/api/v1/simulations/{id}/export/{export_id}` | `GET` | Control | Returns job state, output path, `dataset_sha256`, and file digests |
| Fetch full scenario detail (participants & sampled params) | `/api/v1/simulations/{id}/scenarios/{scenario_id}` | `GET` | **Research-gated (`D17`)** |
| Server-side reference-vs-generated distribution summary (`D09`, `D18`) | `/api/v1/simulations/{id}/distributions` | `GET` | Model-safe (`include_research_split` `D17`-gated) |
| Inspect bounded account history & (D17-gated) scenario memberships | `/api/v1/simulations/{id}/accounts/{account_id}` | `GET` | Model-safe (`research` block `D17`-gated) |
---

## 3. Simulation Lifecycle State Machine

```text
                       POST /start                     POST /pause
  [POST /simulations] ─────────────► [running] ◄────────────────────► [paused]
       [created]                         │         POST /resume           │
           │                             │                                │
           │ POST /stop                  ├──► [completed]                 │ POST /stop
           │                             │    (tx count / horizon met)    │
           │                             │                                │
           │                             ├──► [failed]                    │
           │                             │    (unrecoverable internal err)│
           ▼                             ▼                                ▼
       [stopped] ◄────────────────── POST /stop ◄─────────────────────────┘
       (terminal)                    [completed] / [failed] (terminal)

```

### Allowed Transitions & Rejection Matrix

| Current State | Allowed Actions | Next State | Rejected Actions (`409 Conflict`) |
| --- | --- | --- | --- |
| `created` | `start`, `stop`, `PATCH /speed`, `DELETE` | `running`, `stopped`, `created`, removed | `pause`, `resume`, `POST /export` (if `0` txs) |
| `running` | `pause`, `stop`, `PATCH /speed`, `POST /scenarios`, `POST /scenarios/{sid}/abort`, *(internal: complete / fail)* | `paused`, `stopped`, `running`, `completed`, `failed` | `start`, `resume`, `DELETE` |
| `paused` | `resume`, `stop`, `PATCH /speed`, `POST /scenarios`, `POST /scenarios/{sid}/abort` | `running`, `stopped`, `paused` | `start`, `pause`, `DELETE` |
| `stopped` | `GET`, `POST /export`, `DELETE` | *(terminal)* | `start`, `pause`, `resume`, `stop`, `POST /scenarios` |
| `completed` | `GET`, `POST /export`, `DELETE` | *(terminal)* | `start`, `pause`, `resume`, `stop`, `POST /scenarios` |
| `failed` | `GET`, `DELETE` | *(terminal)* | `start`, `pause`, `resume`, `stop`, `POST /scenarios`, `POST /export` |

Every invalid transition leaves simulation state completely unmodified and returns **`409 Conflict`** with `application/problem+json` type `urn:styx:problem:invalid-state-transition`, including `current_state`, `attempted_action`, and `allowed_actions`.

---

## 4. Request & Response JSON Schemas

All timestamps use UTC epoch seconds (`i64`) for event-time fields and RFC 3339 strings (`"2026-12-22T13:30:00Z"`) for wall-clock audit timestamps.

### 4.1 `POST /api/v1/simulations` — Create Simulation

**Request (`application/json`, `deny_unknown_fields`):**

```json
{
  "profile_id": "ibm_aml_hi_small_train",
  "adapter_config": "configs/adapters/ibm_aml_hi_small.toml",
  "seeds": {
    "population": 1465473025,
    "behaviour": 1465473026,
    "scenario": 1465473027
  },
  "generator": {
    "target_tx_count": 100000,
    "batch_size": 2000,
    "num_threads": 4,
    "amount_jitter_scale": 0.25,
    "preference_affinity": 0.70,
    "scaling_exponent": 0.85,
    "horizon_secs": null
  },
  "fraud": {
    "enabled": true,
    "kb_dir": "typologies",
    "mode": "random",
    "rate": { "kind": "target_fraud_fraction", "prevalence": 0.01 },
    "prevalence_tolerance_rel": 0.05,
    "warmup_override": "enabled"
  },
  "stream": {
    "speed_factor": 60.0,
    "replay_buffer_frames": 1024,
    "heartbeat_interval_secs": 15
  }
}

```

**Response (`201 Created`, `Location: /api/v1/simulations/sim_26c400c7b075dd0d`):**

```json
{
  "simulation_id": "sim_26c400c7b075dd0d",
  "state": "created",
  "created_at_utc": "2026-12-22T13:30:00Z",
  "started_at_utc": null,
  "ended_at_utc": null,
  "config_hash": "9c2e8a41...64hex",
  "profile_hash": "18f40b7d...64hex",
  "kb_version": "0.1.0+63566658789b0529",
  "seeds": {
    "population": 1465473025,
    "behaviour": 1465473026,
    "scenario": 1465473027
  },
  "speed_factor": 60.0,
  "progress": {
    "emitted_tx_count": 0,
    "target_normal_tx_count": 100000,
    "current_sim_epoch_secs": null,
    "horizon_start_epoch_secs": 1661990400,
    "horizon_end_epoch_secs": 1663545540,
    "active_model_subscribers": 0,
    "active_research_subscribers": 0
  }
}

```

*(Note: When `enable_research_stream == false`, `GET /simulations/{id}` omits `active_research_subscribers` or reports `0` and omits fraud counts from `/metrics` so truth volume cannot be inferred indirectly.)*

### 4.2 Control Calls (`POST /start`, `/pause`, `/resume`, `/stop`, `PATCH /speed`)

* `POST /api/v1/simulations/{id}/start` $\to$ `200 OK` returning updated `SimulationStatusResponse`.
* `POST /api/v1/simulations/{id}/pause` $\to$ `200 OK` returning updated `SimulationStatusResponse`.
* `POST /api/v1/simulations/{id}/resume` $\to$ `200 OK` returning updated `SimulationStatusResponse`.
* `POST /api/v1/simulations/{id}/stop` $\to$ `200 OK` returning updated `SimulationStatusResponse`.
* `PATCH /api/v1/simulations/{id}/speed`:
```json
{ "speed_factor": 300.0 }

```


*(Pass `{ "speed_factor": null }` for unthrottled maximum throughput.)* Returns `200 OK` with `{ "simulation_id": "...", "speed_factor": 300.0, "effective_at_sim_epoch_secs": 1662012000 }`.

### 4.3 Research-Gated Scenario Control (`D17`)

* `POST /api/v1/simulations/{id}/scenarios`:

{
  "template_id": "TPL-CYCLE_LOOP-001",
  "trigger_epoch_secs": null,
  "parent_scenario_ref": null
}


*(`trigger_epoch_secs: null` schedules at the next resolution-aligned tick `>= current_sim_epoch_secs`.)* Returns `202 Accepted` with `{ "scenario_id": "SCN-000042", "state": "planned", "template_id": "TPL-CYCLE_LOOP-001", "planned_at_epoch_secs": 1662012060 }`.
* `POST /api/v1/simulations/{id}/scenarios/{scenario_id}/abort`:
```json
{ "reason": "researcher_cancelled" }


Returns `200 OK` with updated `ScenarioRecord` summary (or `409 Conflict` if the scenario is already terminal).

* `GET /api/v1/simulations/{id}/scenarios/{scenario_id}` (`D17` research-gated):
  Returns `200 OK` with `ScenarioDetailDto` (full `ScenarioSummaryDto` plus `participants[]` carrying `role_id`, `account_id`, `home_bank`, `is_fresh`, `warmup_tx_count`, `sampled_params`, and `rng_reference`) to populate the dashboard Scenario Inspector and network focus controls without bloating `GET /scenarios`. Returns `404` if unknown and `403` when research mode is disabled or caller lacks `research` scope.
```

### 4.4 Model-Safe `TransactionDto` vs. Research-Only `TransactionTruthDto` (`D05`)

**`TransactionDto` (emitted on `/stream/transactions` — compile-time free of truth fields):**

```json
{
  "transaction_id": "TX-000000000042",
  "timestamp_epoch": 1661990460,
  "source_bank": "BNK-000014",
  "source_account": "ACC-918273645510",
  "destination_bank": "BNK-000003",
  "destination_account": "ACC-440192837461",
  "amount_sent": { "minor_units": 452310, "currency": "USD" },
  "amount_received": { "minor_units": 452310, "currency": "USD" },
  "payment_format": "ACH"
}

```

**`ResearchRecordDto` (emitted ONLY on `/stream/research` when `D17` research mode is enabled):**

```json
{
  "transaction": { "...TransactionDto..." },
  "truth": {
    "transaction_id": "TX-000000000042",
    "is_fraud": true,
    "generation_source": "injected",
    "typology_id": "TYP-SMURF-001",
    "scenario_id": "SCN-000007",
    "parent_scenario_ref": null,
    "injection_timestamp_epoch": 1661990400,
    "injection_mode": "random",
    "rng_reference": {
      "domain": "Scenario",
      "substream_id": 7,
      "counter_start": 0,
      "counter_len": 14
    },
    "kb_version": "0.1.0+63566658789b0529",
    "annotations": {
      "role": "originator",
      "step_index": "0",
      "leg_type": "scatter_leg",
      "primitive": "ScatterGather"
    }
  }
}

```

### 4.5 Dashboard Aggregation Endpoints (`D18`)

* **`GET /api/v1/simulations/{id}/metrics`:** Returns rolling 1-minute / 5-minute throughput (`tx_per_sec`), cumulative count, current `sim_epoch_secs`, top payment format & currency shares, and downsampled time-series buckets (capped at `240` points for `uPlot`). Research-only fields (`injected_tx_count`, `active_scenarios`, `achieved_prevalence`) are included **only** when research mode is enabled and the caller holds `research` scope.
* **`GET /api/v1/simulations/{id}/graph?account_id=<ACC>&hops=2&max_nodes=300&max_edges=1000`:** Server-side bounded subgraph snapshot for `sigma.js` + `graphology`:
```json
{
  "simulation_id": "sim_26c400c7b075dd0d",
  "as_of_tx_count": 45000,
  "truncated": true,
  "total_nodes": 14820,
  "total_edges": 45000,
  "nodes": [{ "id": "ACC-918273645510", "home_bank": "BNK-000014", "out_degree": 12, "in_degree": 9 }],
  "edges": [{ "source": "ACC-918273645510", "target": "ACC-440192837461", "tx_count": 3, "total_minor": 1205000 }]
}

* **`GET /api/v1/simulations/{id}/graph?focus=top_hubs|account|scenario&account_id=<ACC>&scenario_id=<SCN>&hops=1&max_nodes=300&max_edges=1000&include_truth=false`:**
  Server-side bounded subgraph snapshot for `sigma.js` + `graphology` (`1 <= hops <= 2`, hard ceilings `max_nodes <= 500`, `max_edges <= 2000`). Setting `focus=scenario` or `include_truth=true` requires `D17` research mode enabled and `research` scope (otherwise returns `403`). When `include_truth=false` (default), nodes and edges contain strictly model-visible fields:
  ```json
  {
    "simulation_id": "sim_000001_26c400c7",
    "as_of_tx_count": 45000,
    "focus": "top_hubs",
    "truncated": true,
    "total_nodes": 14820,
    "total_edges": 45000,
    "nodes": [{ "id": "ACC-918273645510", "home_bank": "BNK-000014", "out_degree": 12, "in_degree": 9 }],
    "edges": [{ "source": "ACC-918273645510", "target": "ACC-440192837461", "tx_count": 3, "total_minor": 1205000 }]
  }
  ```
  When `include_truth=true` is authorized, nodes may additionally include `classification` (`"normal" | "warm_up" | "injected"`), `scenario_ids`, and `is_fresh`, and edges may include `injected_tx_count`, `warmup_tx_count`, and `typology_ids`.

* **`GET /api/v1/simulations/{id}/distributions?currency=<CODE>&payment_format=<FMT>&include_research_split=false`:**
  Server-side streaming reference-vs-generated distribution comparison computed against the simulation's pinned `NormalProfile` in $O(1)$ memory (`D08`, `D09`, `D18`). Setting `include_research_split=true` requires `D17` research mode and `research` scope (otherwise `403`):
  ```json
  {
    "simulation_id": "sim_000001_26c400c7",
    "as_of_tx_count": 45000,
    "stratum": { "currency": null, "payment_format": null },
    "effect_sizes": {
      "amount_log_ks_d": 0.0184,
      "format_jsd_bits": 0.0021,
      "currency_jsd_bits": 0.0014,
      "diurnal_jsd_bits": 0.0089,
      "self_loop_rate_gap": 0.0031,
      "same_bank_rate_gap": 0.0044,
      "cross_currency_rate_gap": 0.0012
    },
    "log_amount_bins": {
      "bin_edges": [-4.605, -4.210, "...65 edges for 64 bins..."],
      "reference_density": [0.0012, "..."],
      "generated_density": [0.0011, "..."],
      "injected_density": null
    },
    "diurnal_24h": {
      "reference_shares": ["...24 values..."],
      "generated_shares": ["...24 values..."]
    },
    "payment_formats": [{ "label": "ACH", "reference_share": 0.418, "generated_share": 0.421 }],
    "currencies": [{ "label": "USD", "reference_share": 0.551, "generated_share": 0.548 }]
  }

* **`GET /api/v1/simulations/{id}/accounts/{account_id}?limit=50`:**
  Returns bounded per-account counters (`home_bank`, `out_degree`, `in_degree`, `total_sent_minor`, `total_received_minor`, `first_seen_epoch`, `last_seen_epoch`) and the most recent transactions (`1 <= limit <= 100`, default `50`) involving `account_id` from an in-memory bounded ring buffer. Research-only `scenario_memberships[]` and per-transaction truth provenance are populated **only** when `D17` research mode is enabled and the caller holds `research` scope.


* **`GET /api/v1/simulations/{id}/distributions?window=all|6h|24h|72h&currency=<CODE>&payment_format=<FMT>&include_research_split=false`:**
  Server-side streaming reference-vs-generated distribution comparison computed against the simulation's pinned `NormalProfile` over either the cumulative run (`all`) or a rolling simulated-time window (`6h`, `24h`, `72h`) in bounded $O(1)$ memory (`D08`, `D09`, `D18`). Setting `include_research_split=true` requires `D17` research mode enabled and `research` scope (otherwise returns `403`).
```



---

## 5. Error Model (`application/problem+json`, RFC 9457)

All error responses return `Content-Type: application/problem+json` and include `X-Request-Id`:

```json
{
  "type": "urn:styx:problem:invalid-state-transition",
  "title": "Invalid simulation state transition",
  "status": 409,
  "detail": "Cannot execute 'pause' while simulation 'sim_26c400c7b075dd0d' is in state 'created'.",
  "instance": "/api/v1/simulations/sim_26c400c7b075dd0d/pause",
  "code": "INVALID_STATE_TRANSITION",
  "request_id": "req_01JEXAMPLE9K2M",
  "state_transition": {
    "current_state": "created",
    "attempted_action": "pause",
    "allowed_actions": ["start", "stop", "update_speed", "delete"]
  }
}

```

### Canonical Problem Catalog

| HTTP Status | `type` URN | `code` | Trigger Condition |
| --- | --- | --- | --- |
| `400` | `urn:styx:problem:malformed-request` | `MALFORMED_REQUEST` | Invalid JSON syntax, invalid query parameter, or malformed `Last-Event-ID` |
| `401` | `urn:styx:problem:unauthorized` | `UNAUTHORIZED` | Missing or invalid `Authorization: Bearer` token when auth is enabled |
| `403` | `urn:styx:problem:research-stream-disabled` | `RESEARCH_STREAM_DISABLED` | Access to `/stream/research` or `/scenarios` when `enable_research_stream == false` (`D17`) |
| `403` | `urn:styx:problem:insufficient-scope` | `INSUFFICIENT_SCOPE` | Token lacks required scope (e.g., `model` token calling `/stream/research` or control route) |
| `404` | `urn:styx:problem:simulation-not-found` | `SIMULATION_NOT_FOUND` | Unknown `{id}` |
| `404` | `urn:styx:problem:resource-not-found` | `RESOURCE_NOT_FOUND` | Unknown `profile_id`, `typology_id`, `scenario_id`, or `export_id` |
| `409` | `urn:styx:problem:invalid-state-transition` | `INVALID_STATE_TRANSITION` | Illegal lifecycle transition or deleting a running/paused simulation |
| `409` | `urn:styx:problem:idempotency-conflict` | `IDEMPOTENCY_CONFLICT` | Same `Idempotency-Key` reused with a different canonical request body |
| `410` | `urn:styx:problem:resume-cursor-expired` | `RESUME_CURSOR_EXPIRED` | `Last-Event-ID` evicted from replay ring buffer when `?on_gap=reject` |
| `422` | `urn:styx:problem:validation-error` | `VALIDATION_ERROR` | Unknown fields, out-of-range prevalence/speed, invalid KB template, or bad seeds (includes `errors: [{ pointer, reason }]`) |
| `429` | `urn:styx:problem:rate-limit-exceeded` | `RATE_LIMIT_EXCEEDED` | Control API rate limit exceeded |
| `503` | `urn:styx:problem:capacity-exceeded` | `CAPACITY_EXCEEDED` | `max_concurrent_simulations` or `max_sse_subscribers_per_sim` reached |
| `500` | `urn:styx:problem:internal-error` | `INTERNAL_ERROR` | Unexpected server error (never leaks stack traces to clients) |

---

## 6. Idempotency for Control Calls

1. **`Idempotency-Key` Header (All Mutating `POST` Routes):**
* Accepted on `POST /simulations`, `/start`, `/pause`, `/resume`, `/stop`, `/scenarios`, `/scenarios/{sid}/abort`, and `/export` (max `128` printable ASCII chars).
* Server stores `(route_key, simulation_id, idempotency_key) -> (request_body_sha256, status_code, response_body, created_at)` in a bounded LRU+TTL cache (`1,000` entries, `15 min` TTL).
* **Exact Replay:** Same key + identical canonical SHA-256 request body returns the original HTTP status and JSON body with header `Idempotency-Replayed: true`, without re-executing the transition or duplicating a scenario injection.
* **Payload Mismatch:** Same key + different request body returns **`409 Conflict`** (`urn:styx:problem:idempotency-conflict`).


2. **Without `Idempotency-Key`:**
* `PATCH /simulations/{id}/speed` is naturally idempotent (`200 OK` on repeated identical values).
* Lifecycle transitions (`start`, `pause`, `resume`, `stop`) enforce strict state-machine validation and return `409 Conflict` when already in an incompatible state, ensuring client bugs are never silently masked.



---

## 7. SSE Event Types, Framing, `Last-Event-ID` Resume, & Heartbeats

Both `/api/v1/simulations/{id}/stream/transactions` and `/api/v1/simulations/{id}/stream/research` return `Content-Type: text/event-stream`, `Cache-Control: no-cache`, and `X-Accel-Buffering: no`.

### 7.1 Query Parameters

| Parameter | Default | Allowed Values | Semantics |
| --- | --- | --- | --- |
| `framing` | `batch` | `batch` | `single` | Batch frames pack contiguous transactions for high throughput (`D18`); `single` emits one transaction per SSE frame |
| `max_batch_size` | `250` | `1..=5000` | Max transactions packed into a single `tx_batch` / `research_batch` frame |
| `flush_ms` | `100` | `10..=2000` | Max wait before flushing a partial batch |
| `slow_consumer` | `disconnect` | `disconnect` | `drop_oldest` | Per-client overflow action (see Section 8) |
| `on_gap` | `notify` | `notify` | `reject` | Behavior when `Last-Event-ID` was evicted from replay buffer (`notify` emits `stream_lagged`; `reject` returns `410 Gone`) |

### 7.2 SSE Event Catalog

| `event:` Name | Model Stream | Research Stream | Carries `id:`? | Payload Schema |
| --- | --- | --- | --- | --- |
| `tx_batch` | Yes (`framing=batch`) | No | Yes | `{ "seq": u64, "sim_epoch_secs": i64, "transactions": [TransactionDto] }` |
| `tx` | Yes (`framing=single`) | No | Yes | `{ "seq": u64, "transaction": TransactionDto }` |
| `research_batch` | No | Yes (`framing=batch`) | Yes | `{ "seq": u64, "sim_epoch_secs": i64, "records": [ResearchRecordDto] }` |
| `research_tx` | No | Yes (`framing=single`) | Yes | `{ "seq": u64, "record": ResearchRecordDto }` |
| `scenario_event` | No | Yes | Yes | `{ "seq": u64, "event_kind": "planned"|"activated"|"completed"|"aborted", "scenario": ScenarioSummaryDto }` |
| `state_changed` | Yes | Yes | Yes | `{ "seq": u64, "from": SimulationState, "to": SimulationState, "reason": String? }` |
| `stream_lagged` | Yes | Yes | No | `{ "requested_seq": u64?, "first_available_seq": u64, "missed_frames": u64, "action": "continue"|"disconnect" }` |
| `heartbeat` | Yes | Yes | **No** | `{ "sim_id": String, "state": SimulationState, "sim_epoch_secs": i64?, "emitted_tx_count": u64, "server_time_utc": String }` |
| `stream_end` | Yes | Yes | Yes | `{ "seq": u64, "final_state": "completed"|"stopped"|"failed", "total_emitted_txs": u64 }` |

### 7.3 Wire Example & `Last-Event-ID` Resume

```text
retry: 3000

id: sim_26c400c7b075dd0d:104
event: tx_batch
data: {"seq":104,"sim_epoch_secs":1661990460,"transactions":[...]}

event: heartbeat
data: {"sim_id":"sim_26c400c7b075dd0d","state":"paused","sim_epoch_secs":1661990460,"emitted_tx_count":26000,"server_time_utc":"2026-12-22T13:31:15Z"}

```

* **Monotone Event IDs:** Every stateful frame carries `id: <sim_id>:<seq>` (`seq >= 1`, strictly increasing per simulation). Heartbeats omit `id:` so reconnecting clients never overwrite their last processed data sequence number.
* **Bounded Replay Ring Buffer:** Each simulation retains the last `replay_buffer_frames` (default `1,024`, hard memory cap `16 MiB`) inside `styx-stream`.
* **Resume Semantics:** A client sending `Last-Event-ID: sim_26c400c7b075dd0d:104` receives buffered frames `105..=head` in order before seamlessly switching to live delivery. If `104` has already been evicted, `?on_gap=notify` emits one `stream_lagged` frame followed by `first_available_seq..`, whereas `?on_gap=reject` rejects the HTTP request with `410 Gone`.

---

## 8. Backpressure & Slow-Consumer Policy

### Policy Comparison & Justification

| Option | Behavior Under Stalled Client | Verdict |
| --- | --- | --- |
| Unbounded server buffer | Memory grows linearly until process OOM | **Rejected** |
| Stall generator on slow SSE client | One hung browser tab freezes all other consumers and destroys event-time pacing | **Rejected for fan-out** |
| Silent `drop_oldest` for all clients | Silently drops laundering transactions from an online ML detector, invalidating PR-AUC / recall@k evaluations | **Rejected as default** |
| **Two-Layer Bounded Policy (`disconnect` default, opt-in `drop_oldest` for UI)** | Bounded generator-to-hub backpressure + isolated per-client queues (`128` frames); loud disconnect for evaluation consumers, smooth edge-tracking for dashboard previews | **Selected** |

### Exact Two-Layer Mechanics (`styx-stream`)

1. **Layer 1 — Producer $\to$ Stream Hub (True Backpressure):**
* Generator / merger worker pushes into a bounded `tokio::sync::mpsc::channel` (`capacity = 64` batches). When the pacer or hub is full (or simulation is `paused`), the producer blocks cleanly with $O(1)$ memory footprint.


2. **Layer 2 — Stream Hub $\to$ Subscribers (Per-Client Isolation):**
* Each connected SSE client gets a dedicated bounded channel (`capacity = 128` frames).
* **`slow_consumer=disconnect` (Default — Model & Research Consumers):** If a subscriber's queue is full when a new frame arrives, the hub marks the subscriber lagged, enqueues a terminal `stream_lagged` (`action: "disconnect"`) control signal, and closes the SSE stream cleanly. No data is silently dropped; the client knows an overflow happened and can reconnect with `Last-Event-ID`.
* **`slow_consumer=drop_oldest` (Opt-In — Dashboard Live Preview):** Evicts the oldest queued frame in that client's private ring queue and increments `dropped_since_last`, emitting a `stream_lagged` (`action: "continue"`) notice before the next delivered frame.



---

## 9. Rate Limiting by Simulation Speed Factor (`D15`)

* `speed_factor: Option<f64>` defines simulated seconds elapsed per wall-clock second (`None` = unthrottled `"max"`).
* Pacing runs exclusively inside `styx-stream::StreamPacer`:
* Anchors `(anchor_wall: Instant, anchor_sim_epoch: i64)` on the first emitted timestamp bucket.
* For any subsequent timestamp bucket `ts`:

$$\Delta t_{\text{wall}} = \frac{\max(0,\; \text{ts} - \text{anchor\_sim\_epoch})}{\text{speed\_factor}}$$



Sleeps asynchronously (interruptible immediately by `pause`, `stop`, or `PATCH /speed`) until `anchor_wall + Δt_wall`.
* **Atomic Timestamp Buckets:** All transactions sharing `ts` are flushed together without splitting (`INV-S3`).
* **Clean Re-Anchoring:** Calling `PATCH /speed` or `POST /resume` resets `(anchor_wall = Instant::now(), anchor_sim_epoch = last_emitted_epoch)` so paused time never triggers a wall-clock catch-up burst.
* **Determinism Invariant (`INV-STR-2`):** The ordered sequence of emitted transactions (and every `TransactionId` and field) is **bit-identical** at `speed_factor = 1.0`, `60.0`, `10_000.0`, and `null` (`D15`).



---

## 10. Model-Facing vs. Research-Facing Separation & Authorization (`D05`, `D17`)

1. **Compile-Time Separation (`D05`):**
* The Axum handler for `GET /api/v1/simulations/{id}/stream/transactions` only receives `ModelStreamHandle` and serializes `TransactionDto`. Ground-truth types (`TransactionTruth`, `ScenarioRecord`) are never in scope in that module.


2. **Feature Flag Gate (`D17`):**
* Server configuration (`ApiServerConfig`) sets:
* `bind_addr`: `"127.0.0.1:8080"` (default)
* `enable_research_stream`: `false` (default)
* `max_concurrent_simulations`: `4` (default)


* When `enable_research_stream == false`, all requests to `/stream/research` and `/scenarios*` short-circuit in middleware with `403 Forbidden` (`urn:styx:problem:research-stream-disabled`).


3. **Optional Scoped Bearer Token Authorization:**
* When no tokens are configured on loopback `127.0.0.1`, local model/control calls succeed without auth (research endpoints still require `enable_research_stream = true`).
* When tokens are configured (`model_token`, `control_token`, `research_token`, or a single admin `api_token`), every non-public route requires `Authorization: Bearer <token>` compared in constant time:
* `model` scope: read-only access to `/profiles`, `/typologies`, `/templates`, `/simulations`, `/stream/transactions`, `/metrics` (model-safe), `/graph`.
* `control` scope: `model` scope + `POST/DELETE /simulations`, `/start`, `/pause`, `/resume`, `/stop`, `/speed`, `/export`.
* `research` scope: `control` scope + `/stream/research`, `/scenarios*`, and truth counters in `/metrics` (still gated by `enable_research_stream = true`).


* **No URL Token Leakage:** Query-string tokens (`?token=...`) are intentionally unsupported so credentials never enter proxy/access logs. The Phase 12 React dashboard consumes SSE via `fetch` `ReadableStream` (or `@microsoft/fetch-event-source`), sending standard `Authorization: Bearer` headers.



---

## 11. OpenAPI 3.1 Generation Approach (`utoipa` vs. Hand-Written Spec)

| Criterion | `utoipa` + `utoipa-axum` (Code-First, **Recommended**) | Hand-Written `openapi.yaml` |
| --- | --- | --- |
| **Contract-to-code drift** | Zero drift: JSON schemas derive directly from Rust `#[derive(Serialize, Deserialize, ToSchema)]` types and Axum routes | Requires manual synchronization on every DTO or route edit |
| **Licensing & Rust 2024 / Axum 0.8** | `MIT OR Apache-2.0` (passes `cargo-deny`), native Axum `0.8` path syntax via `utoipa-axum` | Zero extra dependencies |
| **Phase 12 TypeScript codegen** | Live `GET /api/v1/openapi.json` + committed `docs/openapi.json` snapshot drive typed TS client generation | Manual TS interfaces |
| **SSE representation** | Requires explicit `#[utoipa::path]` `text/event-stream` annotations referencing `ToSchema` SSE payload structs | Direct YAML authoring |

**Decision:** Use **`utoipa` + `utoipa-axum`** in `P11.3` to generate OpenAPI 3.1 dynamically at `GET /api/v1/openapi.json`, register every SSE event struct as a named `ToSchema` component, and add a `just` / integration test that checks `docs/openapi.json` stays byte-identical to the compiled router schema in CI.

---

## 12. API Versioning Policy

* **Path Major Version:** All versioned routes live under `/api/v1/...`. Every response carries `X-Styx-Api-Version: 1.0`.
* **Non-Breaking (Stays on `/api/v1`):** Adding new endpoints, adding optional request fields with defaults, adding new response fields, adding new SSE `event:` names, or adding new `urn:styx:problem:*` error URNs.
* **Breaking (Requires `/api/v2`):** Removing/renaming fields or routes, changing field types or money units, changing state-machine HTTP status codes, or altering `TransactionDto` semantics. When `/api/v2` is introduced, `/api/v1` emits standard RFC 8594 `Deprecation` and `Sunset` headers during the overlap window.

---

## 13. Formal API & Streaming Invariants (`INV-API-*`, `INV-STR-*`)

| ID | Formal Invariant |
| --- | --- |
| `INV-API-1` | No payload emitted on `GET /api/v1/simulations/{id}/stream/transactions` ever contains ground-truth or scenario fields (`D05`). |
| `INV-API-2` | `GET /stream/research` and `/scenarios*` return `403 Forbidden` whenever `enable_research_stream == false`, and whenever a `model`-scoped token attempts access (`D17`). |
| `INV-API-3` | Every invalid lifecycle transition returns `409 Conflict` (`application/problem+json`) without mutating simulation state. |
| `INV-API-4` | Replaying a mutating `POST` with the same `Idempotency-Key` and canonical body returns the cached response without duplicate side effects; a differing body returns `409 Conflict`. |
| `INV-STR-1` | SSE sequence IDs are strictly monotone (`seq_{i+1} > seq_i`) and emitted transaction timestamps are non-decreasing (`INV-S3`). |
| `INV-STR-2` | Changing `speed_factor` never alters emitted transaction contents, ordering, or hashes (`D15`). |
| `INV-STR-3` | Memory stays bounded under slow/stalled subscribers (`disconnect` closes lagged evaluation clients cleanly; `drop_oldest` bounds UI client queues with explicit `stream_lagged` counts). |

---

## 14. Planned Acceptance Tests (`P11.2` – `P11.4`)

1. **`P11.2` (`styx-stream`):**
* Producer-to-hub backpressure & bounded RSS test under stalled consumers (`INV-STR-3`).
* Speed-factor determinism test: `100x` vs `10_000x` vs unthrottled produces byte-identical transaction streams (`INV-STR-2`).
* `Last-Event-ID` ring-buffer exact replay + evicted-cursor `notify` (`stream_lagged`) and `reject` (`410`) tests.
* Slow-consumer `disconnect` (default) vs `drop_oldest` isolation test proving a slow subscriber never blocks a fast subscriber.
* Compile-time / runtime `ModelStreamHandle` isolation test (`INV-API-1`).


2. **`P11.3` (`styx-api`):**
* Exhaustive simulation state-machine matrix test (all valid and invalid transitions $\to$ exact `409` `problem+json`, `INV-API-3`).
* `Idempotency-Key` exact-replay and payload-conflict tests (`INV-API-4`).
* `D17` security gate tests: research disabled $\to$ `403`, wrong bearer scope $\to$ `403`, missing bearer when auth enabled $\to$ `401`, non-loopback bind without auth rejected at startup.
* Live SSE integration test verifying `tx_batch`, `tx`, `research_batch`, `scenario_event`, `heartbeat`, `Last-Event-ID` reconnect, and `stream_end`.
* OpenAPI 3.1 schema generation (`GET /api/v1/openapi.json`) and snapshot drift test.



```

