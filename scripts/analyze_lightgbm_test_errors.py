
"""Analyze LightGBM prediction errors on the held-out test set."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "processed" / "stage3" / "test.parquet"
MODEL_PATH = ROOT / "models" / "stage3" / "lightgbm_optuna.pkl"
OUTPUT_DIR = ROOT / "reports" / "model_evaluation_supplement"

THRESHOLD = 0.5
BATCH_SIZE = 10000
CASE_COUNT = 30

LABEL_CANDIDATES = ["label_purchase", "label", "target"]
IDENTIFIER_COLUMNS = ["user_id", "item_id", "category_id"]

EXCLUDED_COLUMNS = set(LABEL_CANDIDATES) | set(
    IDENTIFIER_COLUMNS
) | {"timestamp", "event_date"}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading test dataset...")
    original = pd.read_parquet(TEST_PATH)

    label_column = next(
        (c for c in LABEL_CANDIDATES if c in original.columns),
        None,
    )

    if label_column is None:
        raise ValueError("Target label column not found.")

    y = original[label_column].astype(int).to_numpy()

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Test labels must contain both 0 and 1.")

    print("Loading saved Optuna-LightGBM model...")
    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model feature names are unavailable.")

    feature_columns = list(model.feature_names_in_)

    missing = [
        col for col in feature_columns if col not in original.columns
    ]
    invalid = [
        col for col in feature_columns if col in EXCLUDED_COLUMNS
    ]

    if missing or invalid:
        raise ValueError(
            f"Missing features: {missing}; invalid features: {invalid}"
        )

    x = (
        original[feature_columns]
        .copy()
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    print(f"Test rows: {len(x):,}")
    print(f"Features: {len(feature_columns)}")

    probabilities = np.empty(len(x), dtype=float)

    print("Running batch predictions...")

    for start in range(0, len(x), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(x))
        probabilities[start:end] = model.predict_proba(
            x.iloc[start:end]
        )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction probabilities.")

    predictions = (probabilities >= THRESHOLD).astype(int)

    groups = np.select(
        [
            (y == 1) & (predictions == 1),
            (y == 0) & (predictions == 0),
            (y == 0) & (predictions == 1),
            (y == 1) & (predictions == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="UNKNOWN",
    )

    # Keep only identifiers that actually exist.
    existing_ids = [
        col for col in IDENTIFIER_COLUMNS if col in original.columns
    ]

    data = original[existing_ids + feature_columns].copy()
    data["actual_label"] = y
    data["predicted_label"] = predictions
    data["predicted_probability"] = probabilities
    data["error_group"] = groups

    counts = data["error_group"].value_counts()

    print("\nPrediction results:")
    for group in ["TP", "TN", "FP", "FN"]:
        print(f"{group}: {int(counts.get(group, 0)):,}")

    # 1. Feature statistics for each prediction group.
    summary_rows = []

    for group in ["TP", "TN", "FP", "FN"]:
        subset = data.loc[data["error_group"] == group]

        row = {
            "group": group,
            "sample_count": len(subset),
            "mean_predicted_probability": (
                float(subset["predicted_probability"].mean())
                if len(subset) else np.nan
            ),
        }

        for feature in feature_columns:
            row[f"mean_{feature}"] = (
                float(subset[feature].mean())
                if len(subset) else np.nan
            )
            row[f"median_{feature}"] = (
                float(subset[feature].median())
                if len(subset) else np.nan
            )

        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "error_group_feature_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. Compare mistakes with correctly classified samples.
    comparisons = []

    for error_group, reference_group in [("FP", "TN"), ("FN", "TP")]:
        error_subset = data.loc[data["error_group"] == error_group]
        reference_subset = data.loc[
            data["error_group"] == reference_group
        ]

        for feature in feature_columns:
            error_mean = float(error_subset[feature].mean())
            reference_mean = float(reference_subset[feature].mean())

            comparisons.append(
                {
                    "error_group": error_group,
                    "reference_group": reference_group,
                    "feature": feature,
                    "error_mean": error_mean,
                    "reference_mean": reference_mean,
                    "mean_difference": error_mean - reference_mean,
                }
            )

    pd.DataFrame(comparisons).to_csv(
        OUTPUT_DIR / "error_feature_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. Typical high-confidence mistakes.
    fp_cases = (
        data.loc[data["error_group"] == "FP"]
        .nlargest(CASE_COUNT, "predicted_probability")
        .copy()
    )
    fp_cases.insert(0, "case_type", "High-confidence FP")

    fn_cases = (
        data.loc[data["error_group"] == "FN"]
        .nsmallest(CASE_COUNT, "predicted_probability")
        .copy()
    )
    fn_cases.insert(0, "case_type", "High-confidence FN")

    pd.concat([fp_cases, fn_cases], ignore_index=True).to_csv(
        OUTPUT_DIR / "typical_prediction_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4. Error count chart.
    chart_counts = [
        int(counts.get(group, 0)) for group in ["TP", "FP", "FN"]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["TP", "FP", "FN"], chart_counts)

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height()):,}",
            ha="center",
            va="bottom",
        )

    ax.set_title("LightGBM Test Prediction Outcomes")
    ax.set_ylabel("Number of Samples")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "06_prediction_error_counts.png",
        dpi=200,
    )
    plt.close(fig)

    # 5. Plain-text summary.
    summary = [
        "LightGBM Test Error Analysis",
        "============================",
        f"Test samples: {len(data):,}",
        f"Threshold: {THRESHOLD}",
        f"Features: {len(feature_columns)}",
        f"Identifiers available: {existing_ids}",
        "",
    ]

    for group in ["TP", "TN", "FP", "FN"]:
        summary.append(f"{group}: {int(counts.get(group, 0)):,}")

    summary.extend(
        [
            "",
            "Feature differences are descriptive, not causal.",
            "The split is stratified random, not chronological.",
            "No model retuning was performed on the test set.",
        ]
    )

    (OUTPUT_DIR / "error_analysis_summary.txt").write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print("\nERROR ANALYSIS COMPLETED")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
