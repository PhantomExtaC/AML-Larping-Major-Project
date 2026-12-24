import json
import sys
from pathlib import Path

import polars as pl

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/reports/local_check/replay_decisions.parquet")
df = pl.read_parquet(src)
alerts = df.filter(pl.col("decision") == "alert")
others = df.filter(pl.col("decision") != "alert").head(500 - alerts.height)
rows = pl.concat([alerts, others]).sort("transaction_id")
data = {
    "summary": {
        "processed": df.height,
        "alerts": alerts.height,
        "escalations": int(df["escalation_required"].sum()),
        "meanLatency": df["latency_ms"].mean(),
        "p95Latency": df["latency_ms"].quantile(0.95),
        "bands": {b: df.filter(pl.col("risk_band") == b).height for b in ["low", "medium", "high", "critical"]},
    },
    "rows": rows.select("transaction_id", "risk_score", "risk_band", "decision",
                        "escalation_reason", "investigation_deferred").to_dicts(),
}
out = Path("frontend/src/mock/data.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data), encoding="utf-8")
print("wrote", out, "with", rows.height, "rows")
