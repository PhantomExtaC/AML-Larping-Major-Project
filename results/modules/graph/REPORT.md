# Graph results report

## 1. What this module does
It builds a small account graph from transactions strictly before the one being checked,
scores it with a GraphSAGE model, and lists the patterns found as evidence.
It runs after the tabular decision and never changes that decision. Scores are not blended.

## 2. Setup
Data folder: data/processed/hi_small/graph_v1. Training used the training split; model choice used validation.
Features and seeds are in each bundle manifest. Commit: 2f6d95e.

## 3. Main results (tables/results.csv)
| model | evaluation | val_pr_auc |
|---|---|---|
| v0-baseline-weak | all validation rows, full training graph | 0.1043 |
| v1-local | reweighted validation sample, local subgraphs | 0.2064 |

The two rows were evaluated differently, so they are not an exact like-for-like comparison.
Both are far below the tabular models.

## 4. Ablations and trial and error
- v0 is a local rerun of the Colab notebook, using training-set account totals for every transaction.
- v1-local computes account features from the local subgraph, the same way as online use.
  Its validation score was unstable between epochs (figures/v1_local_training.png, made by scripts/graph/make_graph_bundle.py).
- The newest PyTorch release failed with torch_geometric, so version 2.11 was used.
- No ablation has isolated which change caused the difference between v0 and v1-local.

### H1: three graph statistics added to the tabular features (tables/h1_hybrid.csv)

| features | seed | val_pr_auc_estimated |
|---|---|---|
| 132 features | 42 | 0.43 |
| 132 features | 43 | 0.442 |
| 132 features | 44 | 0.414 |
| 132 + 3 graph | 42 | 0.4876 |
| 132 + 3 graph | 43 | 0.4801 |
| 132 + 3 graph | 44 | 0.4674 |

Both arms use the same sampled rows and settings, with three seeds. The graph arm scored higher for every seed. Compare only within this table. Validation was also used for early stopping. Which statistic matters was not tested.

## 5. Explainability results
Each investigation lists loops, fan-in, fan-out, pass-through and the edges involved.
These are deterministic patterns, not measures of what changed the model score. Not yet evaluated with users.

### Account flagging on a Styx sample (tables/styx_flagging.csv)

| measure | value |
|---|---|
| transactions | 10365 |
| accounts | 2564 |
| flagged_accounts | 41 |
| scenario_accounts | 114 |
| precision | 0.659 |
| recall | 0.237 |

Rules were not tuned on this sample. It was analysed after the fact, not live, and most scenario accounts were missed.
Reproduce: python scripts/graph/evaluate_flagging_styx.py

## 6. Cost and speed (tables/cost.csv)
| step | events | p50_ms | p95_ms |
|---|---|---|---|
| build subgraph | 500 | 0.87 | 2.99 |
| score on CPU | 500 | 1.82 | 2.97 |

History availability for the same events (tables/history_availability.csv):

| availability | events |
|---|---|
| graph_available | 498 |
| graph_partially_available | 2 |

## 7. Limitations
- The data is synthetic. Scores are uncalibrated and are not probabilities.
- Validation chose the best epoch, so its score may be optimistic. The test split was not used.
- The v1-local score is estimated from sampled negatives, with one seed.
- Cycle detection does not check that transfers happened in time order.
- Amounts in different currencies are added without conversion.
- Timing was measured on one PC, outside the live system.

## 8. How to reproduce
- results.csv: python scripts/train/reproduce_graphsage_v0.py and python scripts/graph/train_local_v1.py
- v1_local_training.csv: python scripts/graph/train_local_v1.py
- cost.csv and history_availability.csv: python scripts/graph/make_graph_bundle.py
