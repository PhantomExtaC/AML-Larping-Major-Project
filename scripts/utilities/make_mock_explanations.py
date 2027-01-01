import json
from pathlib import Path

import polars as pl

from backend.core.schemas import FeatureRow
from backend.services.explainability.reason_codes import reason_codes
from backend.services.explainability.shap_service import ShapService
from backend.services.inference.registry import load_tabular_scorer

mock = json.loads(Path("frontend/src/mock/data.json").read_text(encoding="utf-8"))["rows"]
alerts = [r["transaction_id"] for r in mock if r["decision"] == "alert"]
others = [r["transaction_id"] for r in mock if r["decision"] != "alert"][:20]

df = (
    pl.scan_parquet("data/processed/hi_small/modeling/splits/validation.parquet")
    .filter(pl.col("transaction_id").is_in(alerts + others))
    .collect()
)
rows = [FeatureRow(transaction_id=r["transaction_id"], features=r) for r in df.to_dicts()]
service = ShapService(load_tabular_scorer())
explanations = service.explain_batch(rows)
data = {str(r.transaction_id): {**e.model_dump(), 'reason_codes': reason_codes(e, service)}
        for r, e in zip(rows, explanations)}
Path("frontend/src/mock/explanations.json").write_text(json.dumps(data), encoding="utf-8")
print("wrote explanations for", len(data), "transactions")
