import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from backend.core.schemas import FeatureRow
from backend.services.explainability.labels import feature_label
from backend.services.explainability.reason_codes import CODES, reason_codes
from backend.services.explainability.shap_service import ShapService
from backend.services.features.feature_contract import FeatureContract
from backend.services.inference.lightgbm_scorer import LightGBMScorer
from backend.services.inference.model_loader import load_xgboost_model
from backend.services.inference.xgboost_scorer import XGBoostScorer

ROOT = Path("research/models/baseline")
LOCAL = Path("results/reports/local_check/a16")
TABLES = Path("results/modules/tabular/tables")

VALIDATION = Path(
    "data/processed/hi_small/modeling/splits/validation.parquet"
)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)

    predictions = pl.read_parquet(
        LOCAL / "validation_predictions.parquet"
    )

    contract = FeatureContract(
        ROOT / "xgboost_f4_v1/feature_definition.json"
    )

    loaded = load_xgboost_model(
        ROOT / "xgboost_f4_v1/model.json",
        contract,
    )

    models = {
        "xgboost_f4_v1": (
            XGBoostScorer(loaded, contract),
            "xgboost_probability",
        ),
        "lightgbm_f4_v2": (
            LightGBMScorer(
                ROOT / "lightgbm_f4_v2/model.txt",
                contract,
            ),
            "lightgbm_probability",
        ),
    }

    summaries = []
    code_counts = []
    details = []

    for name, (scorer, score_column) in models.items():
        print(f"Verifying {name}...", flush=True)

        top = predictions.sort(
            [score_column, "transaction_id"],
            descending=[True, False],
        ).head(20)

        ids = top["transaction_id"].to_list()

        raw = (
            pl.scan_parquet(VALIDATION)
            .filter(pl.col("transaction_id").is_in(ids))
            .select(
                ["transaction_id"]
                + contract.numeric_features
                + list(contract.category_values)
            )
            .collect()
        )

        by_id = {
            row["transaction_id"]: row
            for row in raw.to_dicts()
        }

        rows = []

        for transaction_id in ids:
            source = by_id[transaction_id]

            features = {
                key: value
                for key, value in source.items()
                if key != "transaction_id" and value is not None
            }

            rows.append(
                FeatureRow(
                    transaction_id=transaction_id,
                    features=features,
                )
            )

        service = ShapService(scorer)

        scores = scorer.score_rows(rows)
        margins = scorer.predict_margin(rows)
        explanations = service.explain_batch(rows)

        expected_scores = top[score_column].to_numpy()

        explained_margins = np.array([
            explanation.margin
            for explanation in explanations
        ])

        score_from_margin = 1 / (
            1 + np.exp(-margins.astype(np.float64))
        )

        offline_difference = float(
            np.max(np.abs(scores - expected_scores))
        )

        margin_difference = float(
            np.max(np.abs(margins - explained_margins))
        )

        sigmoid_difference = float(
            np.max(np.abs(scores - score_from_margin))
        )

        np.testing.assert_allclose(
            scores, expected_scores, atol=1e-5, rtol=1e-6
        )

        np.testing.assert_allclose(
            margins, explained_margins, atol=1e-4, rtol=1e-5
        )

        np.testing.assert_allclose(
            scores, score_from_margin, atol=1e-5, rtol=1e-6
        )

        missing_labels = [
            feature
            for feature in service.feature_names
            if feature_label(
                feature, service.labels, contract
            ) is None
        ]

        mapped_labels = {
            feature_label(feature, service.labels, contract)
            for entry in CODES.values()
            for feature in entry["features"]
        }

        reason_counter = Counter()
        alerts_with_codes = 0
        mapped_features = 0
        total_positive_features = 0

        for transaction_id, explanation in zip(ids, explanations):
            codes = reason_codes(explanation, service)

            assert len(codes) <= 3
            assert len(explanation.grouped_categorical) == 3

            assert all(
                entry.shap_value > 0
                for entry in explanation.top_positive
            )

            assert all(
                entry.shap_value < 0
                for entry in explanation.top_negative
            )

            if codes:
                alerts_with_codes += 1

            reason_counter.update(
                entry["code"] for entry in codes
            )

            total_positive_features += len(
                explanation.top_positive
            )

            mapped_features += sum(
                item.feature_name in mapped_labels
                for item in explanation.top_positive
            )

            details.append({
                "model": name,
                "transaction_id": transaction_id,
                "score": explanation.metadata["score"],
                "margin": explanation.margin,
                "reason_codes": codes,
                "top_positive_features": [
                    item.feature_name
                    for item in explanation.top_positive
                ],
            })

        summaries.append({
            "model": name,
            "sample_size": len(rows),
            "labelled_features": (
                len(service.feature_names) - len(missing_labels)
            ),
            "max_offline_score_difference": offline_difference,
            "max_shap_margin_difference": margin_difference,
            "max_sigmoid_score_difference": sigmoid_difference,
            "alerts_with_reason_codes": alerts_with_codes,
            "reason_code_coverage": alerts_with_codes / len(rows),
            "mapped_positive_features": mapped_features,
            "total_positive_features": total_positive_features,
        })

        for code in CODES:
            code_counts.append({
                "model": name,
                "reason_code": code,
                "count": reason_counter[code],
            })

        print(f"{name}: verification passed")

    pl.DataFrame(summaries).write_csv(
        TABLES / "a16_shap_summary.csv"
    )

    pl.DataFrame(code_counts).write_csv(
        TABLES / "a16_reason_code_counts.csv"
    )

    (LOCAL / "shap_sample_details.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print("A16 SHAP verification completed.")


if __name__ == "__main__":
    main()
