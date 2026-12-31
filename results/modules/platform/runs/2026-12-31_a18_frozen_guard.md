# A18 - Frozen-file CI Guard

- Owner: Ansh
- Date: 2026-12-31
- Module: Platform
- Branch: ansh/A18-frozen-guard
- Implementation commit: 9d886b6
- Python: 3.13.17
- Ruff: 0.17.8
- Dataset: Not applicable
- Experiment seed: Not applicable

## Objective

Prevent unauthorized modifications to frozen project
contracts and reference artifacts.

## Implementation

- Frozen path configuration.
- Git-based change detection.
- CCR-OK commit marker validation.
- Protection against unauthorized changes to the frozen list.
- Separate GitHub Actions workflow.

## Reproduction

python -m pytest backend/tests/test_frozen_files.py -v

python -m ruff check scripts/ci/check_frozen_files.py backend/tests/test_frozen_files.py

python scripts/ci/check_frozen_files.py --base origin/main --head HEAD

## Results

- Tests: 7 passed in 4.34 seconds.
- Ruff errors: 0.
- Current branch guard: PASS.
- Results table: tables/a18_frozen_guard.csv.

## Limitations

- Only committed Git changes are inspected.
- CCR marker presence is checked, not human authorization.
- Account ID file protection is deferred until A1 integration.
- Hosted CI verification is pending.
- Mandatory merge protection requires administrator configuration.

## Paper Note

A frozen-file guard detects modifications to predefined
project contracts and checks for documented change-request
markers, helping preserve consistency across team contributions.
