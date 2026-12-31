import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from sklearn.metrics import brier_score_loss

from backend.services.calibration.isotonic import fit_and_check

TABLES = Path("results/modules/tabular/tables")
FIGURES = Path("results/modules/tabular/figures")
LOCAL = Path("results/reports/local_check/a16")

VALIDATION = Path(
    "data/processed/hi_small/modeling/splits/validation.parquet"
)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    predictions = pl.read_parquet(
        LOCAL / "validation_predictions.parquet"
    )

    validation = pl.read_parquet(
        VALIDATION,
        columns=["transaction_id", "timestamp", "is_laundering"],
    )

    if not np.array_equal(
        predictions["transaction_id"].to_numpy(),
        validation["transaction_id"].to_numpy(),
    ):
        raise ValueError("Transaction ID alignment failed.")

    if not np.array_equal(
        predictions["true_label"].to_numpy(),
        validation["is_laundering"].to_numpy(),
    ):
        raise ValueError("Label alignment failed.")

    times = validation["timestamp"].to_numpy()
    order = np.argsort(times, kind="stable")

    labels = predictions["true_label"].to_numpy()[order]
    ordered_times = times[order]
    boundary = ordered_times[len(labels) // 2]

    half = int(
        np.searchsorted(
            ordered_times,
            boundary,
            side="left",
        )
    )

    if not 0 < half < len(labels):
        raise ValueError("Invalid chronological calibration split.")

    if ordered_times[half - 1] >= ordered_times[half]:
        raise ValueError("Calibration timestamps overlap.")

    print("Calibration fit rows:", half)
    print("Calibration evaluation rows:", len(labels) - half)
    print("Fit positives:", int(labels[:half].sum()))
    print("Evaluation positives:", int(labels[half:].sum()))
    print("Fit end timestamp:", times[order[half - 1]])
    print("Evaluation start timestamp:", times[order[half]])

    models = {
        "xgboost_f4_v1": "xgboost_probability",
        "lightgbm_f4_v2": "lightgbm_probability",
    }

    existing = json.loads(
        Path(
            "research/models/baseline/xgboost_f4_v1/calibration.json"
        ).read_text(encoding="utf-8")
    )

    metrics = []
    reliability = []

    fig = Figure(figsize=(10, 5))
    axes = fig.subplots(1, 2)

    for ax, (name, column) in zip(axes, models.items()):
        scores = predictions[column].to_numpy()[order]

        model, (raw_brier, calibrated_brier), bins = (
            fit_and_check(scores, labels, split_index=half)
        )

        existing_brier = None

        if name == "xgboost_f4_v1":
            existing_estimates = np.interp(
                scores[half:],
                existing["x"],
                existing["y"],
            )

            existing_brier = float(
                brier_score_loss(
                    labels[half:],
                    existing_estimates,
                )
            )

        constant_estimate = np.full(
            len(labels) - half,
            labels[:half].mean(),
        )

        constant_brier = float(
            brier_score_loss(labels[half:], constant_estimate)
        )

        metrics.append({
            "model": name,
            "fit_rows": half,
            "evaluation_rows": len(labels) - half,
            "fit_positives": int(labels[:half].sum()),
            "evaluation_positives": int(labels[half:].sum()),
            "raw_brier": raw_brier,
            "refitted_brier": calibrated_brier,
            "existing_calibration_brier": existing_brier,
            "constant_baseline_brier": constant_brier,
        })

        candidate = {
            "x": model.X_thresholds_.tolist(),
            "y": model.y_thresholds_.tolist(),
        }

        (LOCAL / f"{name}_calibration_candidate.json").write_text(
            json.dumps(candidate, indent=2) + "\n",
            encoding="utf-8",
        )

        for low, high, count, estimate, observed in bins:
            reliability.append({
                "model": name,
                "range_low": low,
                "range_high": high,
                "rows": count,
                "mean_estimate": estimate,
                "observed_rate": observed,
            })

        minimum = 0.00001

        estimates = [max(b[3], minimum) for b in bins]
        observed_rates = [max(b[4], minimum) for b in bins]

        ax.plot(
            [minimum, 1],
            [minimum, 1],
            "--",
            color="gray",
            label="Perfect calibration",
        )

        ax.plot(
            estimates,
            observed_rates,
            "o-",
            color="#2563eb",
            label="Isotonic calibration",
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(minimum, 1)
        ax.set_ylim(minimum, 1)
        ax.set_title(name)
        ax.set_xlabel("Mean calibrated estimate")
        ax.set_ylabel("Observed laundering rate")
        ax.legend()
        ax.grid(alpha=0.2)

        print(
            f"{name}: raw Brier={raw_brier:.8f}, "
            f"refitted Brier={calibrated_brier:.8f}"
        )

    pl.DataFrame(metrics).write_csv(
        TABLES / "a16_calibration_metrics.csv"
    )

    pl.DataFrame(reliability).write_csv(
        TABLES / "a16_reliability_bins.csv"
    )

    fig.suptitle("Calibration on the later half of validation")
    fig.tight_layout()

    fig.savefig(
        FIGURES / "a16_reliability.png",
        dpi=180,
        bbox_inches="tight",
    )

    print("Calibration verification completed.")


if __name__ == "__main__":
    main()
