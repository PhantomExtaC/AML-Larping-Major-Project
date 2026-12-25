# Calibration: xgboost_f4_v1

Isotonic fit on the earlier half of validation, measured on the later half. Synthetic data.
Early stopping also used validation, so these results may be optimistic.

Brier score, raw: 0.002014
Brier score, calibrated: 0.000773

| Calibrated range | Rows | Mean estimate | Observed fraud rate |
|---|---|---|---|
| 0 to 0.001 | 345976 | 0.0000 | 0.0001 |
| 0.001 to 0.01 | 32715 | 0.0025 | 0.0035 |
| 0.01 to 0.1 | 1673 | 0.0382 | 0.0478 |
| 0.1 to 0.5 | 364 | 0.2495 | 0.3077 |
| 0.5 to 1 | 95 | 0.8544 | 0.8632 |
