
# GraphSAGE v0 Training Handover (J1)

Data source (replaces T1/T2 zip packs): https://drive.google.com/drive/folders/1DMgfCSC4BydmoNU2vtVsa70Dvl85WEM7
Notebook: `research/notebooks/graphsage_v0_colab.ipynb`

## 1. Colab Environment & Seed
- **Python / PyTorch / PyG:** [FILL IN from notebook cell output]
- **Random Seed:** [FILL IN from notebook]

## 2. Model Definition, Embeddings, Classifier, Loss & Sampler
- **Architecture:** GraphSAGE edge classifier (`v0-baseline-weak`)
- **Embeddings / Edge Classifier / Loss / NeighborSampler:** [FILL IN exact layers, hidden dim, loss, and sampler fanout from notebook]

## 3. Node & Edge Features and Normalization
- **Nodes:** 518,581 indexed by sorted `account_id` (`bank::account`).
- **Node features (12):** Train-only aggregates exported in `graph_v1/nodes.parquet`.
- **Edge features (35):** Leakage-safe Phase 2B features (`EDGE_FEATURES_V1` in `scripts/graph/export_gnn_dataset.py`).
- **Normalization:** Fit on training statistics only. Do not recompute features; consume `graph_v1/` as exported.

## 4. 291-Dimension Classifier Input
- [FILL IN: confirm whether 291 = 2 x 128 node embeddings + 35 edge features, or state exact composition]

## 5. Reference Metrics (v0)
- **Split:** Validation (`graph_v1/validation_edges.parquet`, 761,646 rows)
- **Validation PR-AUC:** ~0.092 (plumbing baseline; compare against XGBoost 0.4204)
- **Validation ROC-AUC / Threshold:** [FILL IN from notebook]

## 6. Weights & Scaler Artifacts
- **Location:** [FILL IN Drive link or path]
- **SHA-256:** [FILL IN]

## 7. Known Weaknesses
- **Static vs. local node feature mismatch:** v0 was trained on full-train static node aggregates, whereas online inference sees a bounded local subgraph. Next training run (T5) should use `subgraph_local` node features.
- **Weak PR-AUC (~0.092):** Treat v0 strictly as a plumbing/bundle baseline, not a competitive detector.

## 8. Regenerating `graph_v1` (Only If Rebuilding From Raw IBM Files)
```powershell
python scripts/data/preprocess_hi_small.py
python scripts/data/preprocess_hi_small_accounts.py
python scripts/data/validate_entity_coverage.py
python scripts/data/build_features_phase2a.py
python scripts/data/validate_features_phase2a.py
python scripts/data/build_features_phase2b.py --stage all
python scripts/data/validate_features_phase2b.py
python scripts/data/create_model_splits.py
python scripts/graph/export_gnn_dataset.py
python scripts/evaluate/build_snapshot.py

Do not alter bank::account IDs, the sorted node index, or the train-only message-passing topology.
'@ | Set-Content -Encoding utf8 docs/TRAINING_HANDOVER.md