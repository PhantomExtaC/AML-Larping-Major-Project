# LightGBM v2 thresholds (validation only, synthetic data)

Budgets match XGBoost's current thresholds.

Training settings:
```
{
  "learning_rate": "0.05",
  "num_leaves": "63",
  "scale_pos_weight": "1.0",
  "seed": "42"
}
```
Validation metrics:
```
{
  "pr_auc": 0.5027786607574299,
  "roc_auc": 0.982810245659596,
  "positives": 760,
  "rows": 761646,
  "positive_rate": 0.0009978388910333671,
  "model": "lightgbm_f4_v2",
  "best_iteration": 536,
  "scale_pos_weight": 1.0,
  "feature_count": 132
}
```
Thresholds:
```
{
  "alert": {
    "threshold": 0.22101251344477574,
    "budget_per_10k": 6.788,
    "xgboost": {
      "flagged": 517,
      "precision": 0.5725,
      "recall": 0.3895
    },
    "lightgbm": {
      "flagged": 517,
      "precision": 0.6557,
      "recall": 0.4461
    }
  },
  "escalation": {
    "threshold": 0.0021583749418088204,
    "budget_per_10k": 256.129,
    "xgboost": {
      "flagged": 19508,
      "precision": 0.0312,
      "recall": 0.8
    },
    "lightgbm": {
      "flagged": 19508,
      "precision": 0.0311,
      "recall": 0.7987
    }
  }
}
```
