# A6 - Rule-based AML detection baseline

Date: 2027-01-01
Owner: Ansh
Implementation commit: 3d07f61e0d27f517277ffee2d386f85ff767944b

## Implementation

- Common RuleScorer and RuleHit interfaces.
- Configurable, label-free feature rules.
- Independent temporal edge index.
- Five cheap graph-rule indicators.
- Same-timestamp isolation and rolling windows.
- Optional GRAPH_RULE escalation through the existing risk policy.
- Investigation budget and deferral behavior preserved.

## Configuration and evaluation

- Dataset: IBM AML HI-Small validation.
- Full validation: 761,646 transactions, 760 positives.
- Feature inputs: frozen offline validation feature columns.
- Graph inputs: chronological transaction replay from cold start.
- Threshold configuration: rules_v1, provisional and untuned.
- Ground truth joined only after predictions were saved.
- The test split was not used.
- Graph escalation remains disabled by default.

## Full validation results

| Rule | Alerts | TP | FP | Precision | Recall | F1 | Alerts/10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| F01_NEW_COUNTERPARTY_BURST | 0 | 0 | 0 | N/A | 0.0000% | 0.000000 | 0.0000 |
| F02_HIGH_PASS_THROUGH | 363 | 0 | 363 | 0.0000% | 0.0000% | 0.000000 | 4.7660 |
| G01_FAN_IN | 5383 | 13 | 5370 | 0.2415% | 1.7105% | 0.004232 | 70.6759 |
| G02_FAN_OUT | 76736 | 99 | 76637 | 0.1290% | 13.0263% | 0.002555 | 1007.5022 |
| G03_RAPID_PASS_THROUGH | 652 | 0 | 652 | 0.0000% | 0.0000% | 0.000000 | 8.5604 |
| G04_DORMANT_REACTIVATION | 5891 | 6 | 5885 | 0.1019% | 0.7895% | 0.001804 | 77.3456 |
| G05_REPEATED_RECIPROCAL | 0 | 0 | 0 | N/A | 0.0000% | 0.000000 | 0.0000 |
| FEATURE_ANY | 363 | 0 | 363 | 0.0000% | 0.0000% | 0.000000 | 4.7660 |
| GRAPH_ANY | 88336 | 118 | 88218 | 0.1336% | 15.5263% | 0.002649 | 1159.8039 |
| ALL_RULES_ANY | 88698 | 118 | 88580 | 0.1330% | 15.5263% | 0.002638 | 1164.5568 |

## Findings

- Combined rules detected 118 of 760 positive transactions.
- The combined rule family generated 88,698 candidate alerts.
- 88,580 combined alerts were false positives.
- Fan-out produced the largest alert volume.
- Feature rules contributed no true positives in this run.
- Rules are experimental indicators, not validated fraud decisions.
- The current configuration is unsuitable for automatic
  operational escalation without further validation and tuning.

## Online/offline smoke verification

- Both paths evaluated the same 2,000 validation transactions.
- Both produced 132 combined candidate alerts and zero true positives.
- Per-transaction rule-mask mismatches: 0.
- This small smoke comparison does not establish full feature parity.

## Regression verification

- 45 A6 tests passed.
- Full backend suite: 189 passed, 1 skipped, 1 deselected.
- Backend and benchmark script Ruff checks passed.

## Limitations

- The complete benchmark used offline feature inputs.
- Only the 2,000-event smoke test exercised online feature inference.
- The graph index starts cold; pre-validation graph history is absent.
- Reciprocal transfers indicate possible cycles but do not prove
  strictly alternating transaction sequences.
- Pass-through ratios do not demonstrate tracing of identical funds.
- The thresholds were not tuned in this baseline experiment.
- Validation results are descriptive, not independent held-out results.
- Detailed rule evidence persistence in operational reports is deferred.

## Recommendation

Retain this configuration as an experimental rule-only baseline.
Keep graph escalation disabled. Any future refinement must use
validation-only threshold selection and explicit alert-budget evaluation.

## Reproduction

```powershell
python -m scripts.evaluate.verify_rules_a6 --feature-source offline
python -m scripts.evaluate.verify_rules_a6 --feature-source offline --max-events 2000
python -m scripts.evaluate.verify_rules_a6 --feature-source online --max-events 2000
python -m pytest -q -m "not data"
python -m ruff check backend
```
