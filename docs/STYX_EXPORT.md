# Styx Compatibility Pack & Export Notes (Cards J2 & J8)

- **Generated from Styx commit:** `8b4a4c66830c` (`styx-api` version `0.1.0`)
- **Profile ID:** `ibm_aml_hi_small`
- **Seeds:** `population=1465473025`, `behaviour=1465473026`, `scenario=1465473027`
- **Sample export (`fixtures/styx/styx_sample_v0/`):** `dataset_sha256 = 4bd4c1aff891e2d19c35af46316820d42fa83e72138b708e59f63b2fa23c166c`, row counts = `{"transactions": 10365, "truth": 10365, "edges": 10365, "accounts": 2884, "banks": 30528}`
- **SSE capture (`fixtures/styx/sse_capture_v1/`):** `1000` normal target txs + 1% fraud + warm-up; `zero_truth_keys_in_model_stream = True`, `monotone_seq_ids = True`
- **Reproduce command:** `python3 scripts/export_compat_pack.py --base-url http://127.0.0.1:8080 --out-dir /tmp/styx_compat_out`

## Key Differences vs. Assumed Section 14.1 Contract
1. **Bind & metadata:** Default port is `127.0.0.1:8080` (not `7878`); health/version/OpenAPI are `GET /health`, `GET /api/v1/version`, `GET /api/v1/openapi.json` (saved in `fixtures/styx/openapi.json`).
2. **Create & speed control:** `POST /api/v1/simulations` uses `#[serde(deny_unknown_fields)]` nested JSON (see `fixtures/styx/api_samples/create_request_sample_10k.json`) and returns `simulation_id` (not `id`). Rate control is `PATCH /api/v1/simulations/{id}/speed` with `{"speed_factor": float | null}` (not `rate_eps`).
3. **Research SSE & extra streams:** Research SSE is `GET /api/v1/simulations/{id}/stream/research` (not `/research/stream`) and emits paired `{"transaction": ..., "truth": ...}` records. Extra routes: `/stream/events`, `/stream/metrics`.
4. **SSE framing & IDs:** Default `?framing=batch` (`event: tx_batch` / `research_batch`); `?framing=single` (`tx` / `research_tx`). `id:` is `<sim_id>:<seq>` emitted on the **last** frame of each batch; `heartbeat` and `stream_lagged` omit `id:`. Unknown query params (e.g. `?include_truth=true`) return HTTP `422`.
5. **Transaction DTO vs. Parquet:** SSE `TransactionDto` has 9 strict keys (`transaction_id`, `timestamp_epoch`, `source_bank`, `source_account`, `destination_bank`, `destination_account`, `amount_sent: {minor_units, currency}`, `amount_received: {minor_units, currency}`, `payment_format`) with `TX-...`/`BNK-...`/`ACC-...` display IDs. Parquet keeps authentic Styx filenames (`transactions.parquet`, `edges.parquet`, `truth.parquet`, `scenarios.json`, `simulation_manifest.json`) so `styx verify` stays valid, with integer IDs (`from_bank`/`to_bank`, `from_account`/`to_account`) and `amount_sent_minor`/`amount_received_minor`/`currency_sent`/`currency_received`.
6. **Truth naming:** `generation_source` uses `"warm_up"` (underscore, not `"warm-up"`). Label is `is_fraud` on SSE and `is_laundering` in `truth.parquet`. `difficulty` and `scenario_split` are not yet top-level fields on `TransactionTruthDto` (planned for card J5 + additive CCR).
7. **Currencies & payment formats:** Exact mapping from `configs/adapters/ibm_aml_hi_small.toml` is exported in `fixtures/styx/currency_and_format_map.json`.
