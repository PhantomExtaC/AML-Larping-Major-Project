# A3 verification run

Date: 2027-01-01
Implementation commit: c223a85e06f83a1c0c9474ab5d887d430911625d

## Results

- IBM smoke replay: 1000 events.
- Real Styx export: 10365 events.
- SSE single framing: 1059 events.
- SSE batch framing: 1059 events.
- Single and batch transaction equality: True.
- Final SSE cursor: sim_000001_02cccb19:6.
- 19 source contract tests passed in 0.87 seconds.
- 61 backend tests passed, 1 skipped in 10.57 seconds.
- Ruff checks passed.

Live server connectivity was not tested.
