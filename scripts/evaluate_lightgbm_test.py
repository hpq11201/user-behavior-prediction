"""Evaluate the saved Optuna-LightGBM on the held-out test set."""

import time
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # type: ignore[import-untyped]  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data" / "processed" / "stage3" / "test.parquet"

MODEL_PATH = ROOT / "models" / "stage3" / "lightgbm_optuna.pkl"

OUTPUT_DIR = ROOT / "reports" / "model_evaluation_supplement"

THRESHOLD = 0.5
BATCH_SIZE = 10000

EXCLUDED_COLUMNS = {
    "label_purchase",
    "label",
    "target",
    "user_id",
    "item_id",
    "category_id",
    "timestamp",
    "event_date",
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading test dataset...")
    data = pd.read_parquet(TEST_PATH)

    label_column = next(
        (col for col in ["label_purchase", "label", "target"] if col in data.columns),
        None,
    )

    if label_column is None:
        raise ValueError("Purchase label not found.")

    y = data[label_column].astype(int).to_numpy()

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    print("Loading saved LightGBM model...")
    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not expose feature_names_in_. "
            "Cannot verify training feature order."
        )

    feature_columns = list(model.feature_names_in_)

    if any(col in EXCLUDED_COLUMNS for col in feature_columns):
        raise ValueError("Model features contain an excluded column.")

    missing = [c for c in feature_columns if c not in data.columns]

    if missing:
        raise ValueError(f"Missing model features: {missing}")

    x = data[feature_columns].copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"Test rows: {len(x):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Positive samples: {int(y.sum()):,}")
    print(f"Positive rate: {float(y.mean()):.6%}")

    print("Running batch prediction...")

    probabilities = np.empty(len(x), dtype=float)

    start = time.perf_counter()

    for begin in range(0, len(x), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(x))

        prediction = model.predict_proba(x.iloc[begin:end])

        probabilities[begin:end] = prediction[:, 1]

    total_seconds = time.perf_counter() - start

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

    metrics = {
        "dataset": "held_out_test",
        "rows": len(y),
        "positive_samples": int(y.sum()),
        "negative_samples": int(len(y) - y.sum()),
        "positive_rate": float(y.mean()),
        "threshold": THRESHOLD,
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_inference_seconds": total_seconds,
        "milliseconds_per_1000_samples": (total_seconds / len(y) * 1000 * 1000),
        "model_file_bytes": MODEL_PATH.stat().st_size,
    }

    output_csv = OUTPUT_DIR / "lightgbm_test_metrics.csv"
    pd.DataFrame([metrics]).to_csv(output_csv, index=False)

    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
    matrix.to_csv(OUTPUT_DIR / "lightgbm_test_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(matrix.to_numpy(), cmap="Blues")
    ax.set_xticks([0, 1], labels=matrix.columns)
    ax.set_yticks([0, 1], labels=matrix.index)
    ax.set_title("LightGBM Test Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:,}",
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_lightgbm_test_confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.6f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("LightGBM Held-out Test ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_lightgbm_test_roc_curve.png", dpi=200)
    plt.close(fig)

    precision_values, recall_values, _ = precision_recall_curve(y, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        recall_values,
        precision_values,
        label=f"Average Precision = {metrics['pr_auc']:.6f}",
    )
    ax.axhline(
        float(y.mean()),
        linestyle="--",
        color="gray",
        label="Positive prevalence",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("LightGBM Held-out Test PR Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_lightgbm_test_pr_curve.png", dpi=200)
    plt.close(fig)

    summary = [
        "Optuna-LightGBM Held-out Test Evaluation",
        "========================================",
        "",
        "Model parameters and threshold were not changed.",
        "Stage 3 split was stratified random, not chronological.",
        "Inference time is batch prediction wall-clock time.",
        "It excludes file loading and model loading.",
        "The test set is evaluated here without tuning.",
        "",
    ]

    for key, value in metrics.items():
        summary.append(f"{key}: {value}")

    (OUTPUT_DIR / "lightgbm_test_summary.txt").write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("LIGHTGBM TEST EVALUATION COMPLETED")
    print("=" * 65)

    for key in [
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "tn",
        "fp",
        "fn",
        "tp",
        "total_inference_seconds",
    ]:
        print(f"{key}: {metrics[key]}")

    print(f"Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
