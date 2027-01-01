# A3 - EventSource implementation and verification

Date: 2027-01-01
Owner: Ansh
Implementation commit: c223a85e06f83a1c0c9474ab5d887d430911625d

## Implementation

- EventSource protocol.
- IBM validation Parquet replay.
- Real Styx TransactionDto adapter.
- Authentic Styx Parquet replay.
- Styx SSE single and batch framing.
- Last-Event-ID request and cursor handling.
- Canonical account identifiers.
- Ground-truth isolation.

## Verification results

| Check | Result |
|---|---|
| IBM source contract tests | 6 passed |
| Styx source contract tests | 13 passed |
| Complete backend regression | 61 passed, 1 skipped |
| IBM validation smoke replay | 1000 transactions |
| Real Styx Parquet replay | 10365 transactions |
| Single SSE replay | 1059 transactions |
| Batch SSE replay | 1059 transactions |
| Single and batch equality | Exact |
| Currency mapping | 15/15 |
| Payment formats | 7/7 |
| Ruff checks | Passed |

## Compatibility

Verified using Johan's J2/J8 compatibility pack.

The adapter follows the official currency mapping,
including JPY exponent 2 and BTC exponent 8.

No frozen model, schema, feature engine or Styx
fixture files were changed.

## Limitations

- Live Styx server connectivity has not been exercised.
- HTTP requests were verified using a mocked transport.
- SSE transcripts are authentic recorded captures.
- Automatic reconnection and exactly-once processing
  are not implemented.
- Warm-up dashboard counter exclusion belongs to A4.
- FileReplaySource loads and sorts the recorded fixture
  in memory.
- Parquet numeric identifier fallback formatting
  has not been independently tested for every identifier case.
- The final test split was not used.

## Reproduction

python -m pytest backend/tests/test_event_source_contract.py backend/tests/test_styx_sources.py -v

python -m pytest -q -m "not data"

python -m ruff check --select E4,E7,E9,F backend/services/pipeline/sources.py backend/tests/test_event_source_contract.py backend/tests/test_styx_sources.py
