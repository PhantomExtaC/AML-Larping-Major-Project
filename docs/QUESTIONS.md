# Open Questions

## A15 - Model-specific threshold policy

- Owner: Ansh
- Confirmation required from: Johan
- Proposed approach: Read alert and escalation thresholds from the active
  model manifest, preserving the existing XGBoost policy as fallback.
- Provisional LightGBM borderline handling: No additional borderline
  escalations below its manifest escalation threshold.
- Provisional high-risk boundary: Midpoint of escalation and alert thresholds.
- XGBoost replay counts preserved across 10,000 events.
- LightGBM manifest thresholds verified through replay.
- Online/offline drift remains unresolved for both models.
- Permanent LightGBM activation remains pending integration verification.
