
"""Generate real LightGBM learning curves for the evaluation report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import (
    LGBMClassifier,
    early_stopping,
    record_evaluation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "stage3"
PARAMS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "stage3"
    / "optuna"
    / "lightgbm_best_params.json"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "model_evaluation_supplement"

RANDOM_STATE = 42
NEGATIVE_TO_POSITIVE_RATIO = 20
MAX_ESTIMATORS = 1500


def find_label_column(data):
    for column in ["label_purchase", "label", "target"]:
        if column in data.columns:
            return column
    raise ValueError("Purchase label column not found.")


def select_features(data, label_column):
    excluded = {
        label_column,
        "user_id",
        "item_id",
        "category_id",
        "timestamp",
        "event_date",
    }

    columns = data.select_dtypes(include=[np.number]).columns

    return [column for column in columns if column not in excluded]


def prepare_xy(data, feature_columns, label_column):
    x = data[feature_columns].copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = data[label_column].astype(int)

    return x, y


def undersample_training_data(x, y):
    positive_indices = y[y == 1].index
    negative_indices = y[y == 0].index

    negative_count = min(
        len(negative_indices),
        len(positive_indices) * NEGATIVE_TO_POSITIVE_RATIO,
    )

    sampled_negative_indices = (
        y.loc[negative_indices]
        .sample(n=negative_count, random_state=RANDOM_STATE)
        .index
    )

    selected_indices = (
        positive_indices.tolist()
        + sampled_negative_indices.tolist()
    )

    sampled_x = x.loc[selected_indices].copy()
    sampled_y = y.loc[selected_indices].copy()

    shuffled_indices = sampled_x.sample(
        frac=1.0,
        random_state=RANDOM_STATE,
    ).index

    sampled_x = sampled_x.loc[shuffled_indices].reset_index(drop=True)
    sampled_y = sampled_y.loc[shuffled_indices].reset_index(drop=True)

    return sampled_x, sampled_y


def plot_metric(results, metric, filename, title):
    rounds = np.arange(1, len(results) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(
        rounds,
        results[f"train_{metric}"],
        label="Undersampled training set",
    )

    plt.plot(
        rounds,
        results[f"validation_{metric}"],
        label="Full validation set",
    )

    plt.xlabel("Boosting iteration")
    plt.ylabel(metric.upper().replace("_", "-"))
    plt.title(title)

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    output_path = OUTPUT_DIR / filename

    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training and validation data...")

    train_data = pd.read_parquet(DATA_DIR / "train.parquet")
    validation_data = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    label_column = find_label_column(train_data)
    feature_columns = select_features(train_data, label_column)

    x_train, y_train = prepare_xy(
        train_data, feature_columns, label_column
    )

    x_validation, y_validation = prepare_xy(
        validation_data, feature_columns, label_column
    )

    x_train, y_train = undersample_training_data(x_train, y_train)

    print(f"Training rows: {len(x_train):,}")
    print(f"Validation rows: {len(x_validation):,}")
    print(f"Features: {len(feature_columns)}")

    train_positive_rate = float(y_train.mean())
    validation_positive_rate = float(y_validation.mean())

    print(f"Training positive rate: {train_positive_rate:.6%}")
    print(
        f"Validation positive rate: "
        f"{validation_positive_rate:.6%}"
    )

    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        best_params = json.load(file)

    model = LGBMClassifier(
        **best_params,
        n_estimators=MAX_ESTIMATORS,
        objective="binary",
        metric=["average_precision", "auc"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    evaluation_history = {}

    print("Training LightGBM and recording learning curves...")

    model.fit(
        x_train,
        y_train,
        eval_set=[
            (x_train, y_train),
            (x_validation, y_validation),
        ],
        eval_names=["train", "validation"],
        eval_metric=["average_precision", "auc"],
        callbacks=[
            record_evaluation(evaluation_history),
            early_stopping(
                stopping_rounds=50,
                first_metric_only=True,
                verbose=False,
            ),
        ],
    )

    train_metrics = evaluation_history["train"]
    validation_metrics = evaluation_history["validation"]

    results = pd.DataFrame(
        {
            "iteration": np.arange(
                1,
                len(train_metrics["average_precision"]) + 1,
            ),
            "train_pr_auc": train_metrics["average_precision"],
            "validation_pr_auc": validation_metrics[
                "average_precision"
            ],
            "train_roc_auc": train_metrics["auc"],
            "validation_roc_auc": validation_metrics["auc"],
        }
    )

    results["train_positive_rate"] = train_positive_rate
    results["validation_positive_rate"] = validation_positive_rate

    csv_path = OUTPUT_DIR / "lightgbm_learning_curves.csv"
    results.to_csv(csv_path, index=False)

    plot_metric(
        results,
        "pr_auc",
        "01_lightgbm_pr_auc_learning_curve.png",
        "LightGBM PR-AUC by Boosting Iteration",
    )

    plot_metric(
        results,
        "roc_auc",
        "02_lightgbm_roc_auc_learning_curve.png",
        "LightGBM ROC-AUC by Boosting Iteration",
    )

    best_iteration = model.best_iteration_

    summary_lines = [
        "LightGBM Learning Curve Evaluation",
        "================================",
        "",
        "Model: Optuna-tuned LightGBM",
        "Split: Stage 3 stratified random split",
        "Training strategy: 20:1 negative undersampling",
        f"Training rows: {len(x_train):,}",
        f"Validation rows: {len(x_validation):,}",
        f"Training positive rate: {train_positive_rate:.6%}",
        f"Validation positive rate: {validation_positive_rate:.6%}",
        f"Best iteration: {best_iteration}",
        "",
        "Important limitations:",
        "Training and validation class proportions differ.",
        "PR-AUC gaps should not be treated as direct",
        "proof of overfitting.",
        "The validation set was also used during Optuna tuning.",
        "This is not an independent test-set evaluation.",
    ]

    summary_path = OUTPUT_DIR / "learning_curve_summary.txt"
    summary_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("LEARNING CURVE GENERATION COMPLETED")
    print("=" * 65)
    print(f"Best iteration: {best_iteration}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
