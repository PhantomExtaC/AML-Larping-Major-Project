# AML Platform API Contract

## Scope

A5 exposes the read-only operational records, bounded file replay,
model information, metrics and live pipeline notifications.

Base URL: http://127.0.0.1:8000

Interactive documentation: /docs

OpenAPI schema: /openapi.json

## REST endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend health |
| POST | /api/v1/simulation/start | Start a bounded file replay |
| GET | /api/v1/simulation/status | Current replay status |
| GET | /api/v1/transactions | Paginated scored transactions |
| GET | /api/v1/transactions/{transaction_id} | Original transaction and decision |
| GET | /api/v1/alerts | Paginated alerts |
| GET | /api/v1/investigations/{transaction_id} | Stored investigation outcome |
| GET | /api/v1/models | Loaded model information |
| GET | /api/v1/metrics | Operational counters |

## Replay lifecycle

The start endpoint accepts source (ibm or styx) and max_events
between 1 and 10000, with a default of 2000.

Example request: `{"source":"ibm","max_events":2000}`.

A successful start request returns HTTP 202.

Replay phases:

- idle
- preparing
- running
- completed
- failed
- cancelled

Only one replay is accepted per application instance.
Repeated start requests return HTTP 409.

Model and snapshot preparation execute in a background thread.
The existing A4 orchestrator performs scoring, persistence and
graph investigation.

Warm-up events update feature and graph state but are excluded
from scored transaction counts.

Current time represents the latest persisted transaction timestamp,
or an empty string before the first scored transaction.

The A5 verification backend explicitly uses NullScorer for graph
integration testing. The configured GraphSAGE model is unchanged.

## Pagination

Transaction and alert endpoints accept:

- limit: default 100, minimum 1, maximum 1000.
- offset: default 0, minimum 0.

Results are ordered by timestamp descending and transaction ID
descending.

The response contains items, limit and offset.

While a replay is active, newly scored transactions may change
offset-based pages.

## Errors

- HTTP 404: requested transaction or investigation does not exist.
- HTTP 409: replay already started.
- HTTP 422: invalid request or query parameter.

Internal investigation and replay exception details are not exposed
to API clients.

Investigation lookup uses the integer transaction ID, not the
investigation UUID. The optional attempt parameter defaults to 1.

## Operational data isolation

Non-evaluation endpoints do not return ground-truth records.
Transaction simulation metadata is excluded from REST responses.

Investigation responses expose the defined operational graph
statistics, not unrestricted metadata or raw exception details.

The Styx replay reads only transaction ID and generation source
from the research export to identify warm-up rows. Laundering
labels are not read by the scoring pipeline.

No truth or evaluation stream is exposed by A5.

## WebSocket

Endpoint: ws://127.0.0.1:8000/stream

The server sends an initial simulation status upon connection,
followed by notifications published through the A4 event bus.

The message_type field identifies the frozen StreamMessage variant.

The connection uses a bounded subscriber queue. Slow clients may
lose older notifications. All initial decisions remain persisted
in SQLite.

Automatic resume and historical WebSocket replay are not implemented.
Clients can recover persisted transaction history through REST.

The stream is notification-only. Client messages do not control
the simulation.

Browser origins must match the permitted development origins.

### transaction_scored

```json
{
  "timestamp": "2027-01-01T06:37:12Z",
  "message_type": "transaction_scored",
  "transaction_id": 3553864,
  "risk_score": 0.6676204204559326,
  "decision": "monitor"
}
```

### alert_created

```json
{
  "timestamp": "2027-01-01T06:37:12Z",
  "message_type": "alert_created",
  "transaction_id": 12345,
  "risk_band": "critical"
}
```

### investigation_updated

```json
{
  "timestamp": "2027-01-01T06:37:13Z",
  "message_type": "investigation_updated",
  "investigation_id": "example-investigation",
  "status": "completed"
}
```

### simulation_status

```json
{
  "timestamp": "2027-01-01T06:37:14Z",
  "message_type": "simulation_status",
  "status": {
    "active": false,
    "processed_count": 200,
    "current_time": "2022-09-07T14:52:00Z",
    "alerts_generated": 0
  }
}
```

### error

```json
{
  "timestamp": "2027-01-01T06:37:14Z",
  "message_type": "error",
  "error_code": "REPLAY_FAILED",
  "details": "Replay failed. See backend logs."
}
```

## Generated frontend types

REST TypeScript definitions are generated from FastAPI OpenAPI.

Schema snapshot: docs/api_openapi.json
Generated file: frontend/src/api/types.ts
Generator: openapi-typescript@7.13.0

Regenerate whenever REST schemas change. Do not edit the generated
TypeScript definitions manually.

WebSocket messages are represented by the examples above because
WebSocket routes are not included in OpenAPI.

## Limitations

- One replay per application lifetime.
- Bounded file replay only; live Styx control is future work.
- No authenticated production access.
- No WebSocket resume or delivery acknowledgements.
- Investigation notifications contain an investigation ID, while
  the REST investigation lookup is keyed by transaction ID.
- Detailed investigation report endpoints are outside this increment.
- Model performance on Styx requires separate evaluation.
- Graph integration is verified with NullScorer.
