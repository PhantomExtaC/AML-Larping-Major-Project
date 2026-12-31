# Graph results report

## 1. What this module does
It builds a small account graph from transactions strictly before the one being checked,
scores it with a GraphSAGE model, and lists the patterns found as evidence.
It runs after the tabular decision and never changes that decision. Scores are not blended.

## 2. Setup
Data folder: data/processed/hi_small/graph_v1. Training used the training split; model choice used validation.
Features and seeds are in each bundle manifest. Commit: a987ee2.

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

## 5. Explainability results
Each investigation lists loops, fan-in, fan-out, pass-through and the edges involved.
These are deterministic patterns, not measures of what changed the model score. Not yet evaluated with users.

## 6. Cost and speed (tables/cost.csv)
| step | events | p50_ms | p95_ms |
|---|---|---|---|
| build subgraph | 500 | 0.78 | 2.9 |
| score on CPU | 500 | 1.19 | 2.41 |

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
