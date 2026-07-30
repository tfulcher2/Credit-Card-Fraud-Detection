"""Train, evaluate, and explain models for credit-card fraud detection."""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODEL_NAMES = ("logistic", "gradient_boosting", "svm", "random_forest")
MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
    "svm": "RBF SVM",
    "random_forest": "Random Forest",
}
PLOT_METRICS = ("Accuracy", "Precision", "Recall", "F1-score")


def load_data(csv_path):
    """Load the dataset, normalize the Class column, and remove duplicates."""
    started = time.perf_counter()
    print(f"Reading dataset from {csv_path}...", flush=True)
    df = pd.read_csv(csv_path)
    print(
        f"Finished reading {len(df):,} rows in "
        f"{time.perf_counter() - started:.1f} seconds.",
        flush=True,
    )

    required_columns = {"Class"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("The input CSV contains no rows")

    step_started = time.perf_counter()
    print("Removing duplicate rows...", flush=True)
    original_rows = len(df)
    df = df.drop_duplicates().copy()
    print(
        f"Removed {original_rows - len(df):,} duplicates in "
        f"{time.perf_counter() - step_started:.1f} seconds.",
        flush=True,
    )

    step_started = time.perf_counter()
    print("Cleaning the Class column...", flush=True)
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
    invalid_classes = set(df["Class"].unique()).difference({0, 1})
    if invalid_classes:
        raise ValueError(f"Class must contain only 0 and 1; found {invalid_classes}")
    print(
        f"Finished cleaning in {time.perf_counter() - step_started:.1f} seconds.",
        flush=True,
    )

    print("Dataset shape after removing duplicates:", df.shape)
    print("Checking for null values...", flush=True)
    null_counts = df.isnull().sum()
    print("Null values:\n", null_counts)
    if null_counts.any():
        raise ValueError("The dataset contains missing values; clean or impute them first")
    print("Class distribution:\n", df["Class"].value_counts(normalize=True))
    print(
        f"Dataset preparation completed in {time.perf_counter() - started:.1f} seconds.",
        flush=True,
    )
    return df


def split_and_scale(df):
    """Split the data and scale the non-PCA Time and Amount columns."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()
    columns_to_scale = [column for column in ("Time", "Amount") if column in X.columns]
    if columns_to_scale:
        scaler = StandardScaler()
        X_train[columns_to_scale] = scaler.fit_transform(X_train[columns_to_scale])
        X_test[columns_to_scale] = scaler.transform(X_test[columns_to_scale])

    print("Training samples:", X_train.shape)
    print("Testing samples:", X_test.shape)
    print(f"Using all {X_train.shape[1]} features:", list(X_train.columns))
    return X_train, X_test, y_train, y_test


def print_results(name, y_test, y_pred, probabilities=None):
    """Print common classification metrics."""
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
    }
    print(f"\n{'=' * 20} {name} {'=' * 20}")
    print("Accuracy:", metrics["Accuracy"])
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))
    if probabilities is not None:
        print("ROC-AUC:", roc_auc_score(y_test, probabilities))
        print("Average precision:", average_precision_score(y_test, probabilities))
    return metrics


def add_bar_labels(axis, bars):
    """Add percentage labels above bars."""
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_model_metrics(results):
    """Display per-model metric charts and one grouped comparison chart."""
    colors = ("#4C78A8", "#F58518", "#54A24B", "#E45756")

    for model_name, metrics in results.items():
        figure, axis = plt.subplots(figsize=(8, 5))
        values = [metrics[metric] for metric in PLOT_METRICS]
        bars = axis.bar(PLOT_METRICS, values, color=colors)
        axis.set_title(f"{MODEL_LABELS[model_name]} Performance")
        axis.set_ylabel("Score")
        axis.set_ylim(0, 1.12)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        add_bar_labels(axis, bars)
        figure.tight_layout()

    figure, axis = plt.subplots(figsize=(11, 6))
    model_names = list(results)
    positions = np.arange(len(model_names))
    width = 0.2
    for index, (metric, color) in enumerate(zip(PLOT_METRICS, colors)):
        values = [results[model_name][metric] for model_name in model_names]
        axis.bar(
            positions + (index - 1.5) * width,
            values,
            width,
            label=metric,
            color=color,
        )

    axis.set_title("Model Performance Comparison")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.08)
    axis.set_xticks(positions, [MODEL_LABELS[name] for name in model_names])
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.legend()
    figure.tight_layout()

    print("\nDisplaying performance charts. Close the chart windows to exit.")
    plt.show()


def explain_model(
    model,
    model_name,
    X_train,
    X_test,
    sample_count,
    background_count,
):
    """Calculate and print mean absolute SHAP feature importances."""
    background = shap.sample(
        X_train, min(background_count, len(X_train)), random_state=42
    )
    samples = shap.sample(X_test, min(sample_count, len(X_test)), random_state=42)

    print(
        f"Calculating SHAP values for {model_name} on {len(samples)} samples...",
        flush=True,
    )
    if model_name in {"gradient_boosting", "random_forest"}:
        explanation = shap.TreeExplainer(model)(samples)
    elif model_name == "logistic":
        explanation = shap.LinearExplainer(model, background)(samples)
    else:
        explainer = shap.Explainer(
            model.decision_function,
            background,
            algorithm="permutation",
            feature_names=list(samples.columns),
        )
        explanation = explainer(samples, max_evals=2 * samples.shape[1] + 1)

    # Some binary classifiers return one explanation per class; use fraud (class 1).
    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]

    importance = pd.DataFrame(
        {
            "feature": samples.columns,
            "mean_absolute_shap": abs(explanation.values).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)
    print(f"\nSHAP feature importance for {model_name}:")
    print(importance.to_string(index=False))


def run_logistic_regression(X_train, X_test, y_train, y_test):
    print("\nTraining Logistic Regression...", flush=True)
    model = LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = print_results("Logistic Regression", y_test, y_pred, probabilities)
    return model, metrics


def run_gradient_boosting(X_train, X_test, y_train, y_test):
    print(
        "\nTraining Gradient Boosting (this can take several minutes)...",
        flush=True,
    )
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        verbose=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = print_results("Gradient Boosting", y_test, y_pred, probabilities)
    return model, metrics


def run_svm(X_train, X_test, y_train, y_test):
    model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        random_state=42,
    )
    print("\nTraining RBF SVM (this is the slowest model)...", flush=True)
    model.fit(X_train, y_train)
    metrics = print_results(
        "RBF SVM", y_test, model.predict(X_test), model.decision_function(X_test)
    )
    return model, metrics


def run_random_forest(X_train, X_test, y_train, y_test):
    print("\nTraining Random Forest...", flush=True)
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = print_results("Random Forest", y_test, y_pred, probabilities)
    return model, metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", default="creditcard.csv", help="Path to the input CSV"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
        help="Models to run (default: all)",
    )
    parser.add_argument(
        "--no-shap", action="store_true", help="Skip SHAP explanations"
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip interactive metric charts"
    )
    parser.add_argument(
        "--shap-samples",
        type=int,
        default=200,
        help="Test samples to explain per model (default: 200)",
    )
    parser.add_argument(
        "--shap-background",
        type=int,
        default=100,
        help="Training samples used as SHAP background (default: 100)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_data(args.csv)
    if args.shap_samples <= 0 or args.shap_background <= 0:
        raise ValueError("--shap-samples and --shap-background must be positive")
    X_train, X_test, y_train, y_test = split_and_scale(df)
    data = (X_train, X_test, y_train, y_test)

    runners = {
        "logistic": run_logistic_regression,
        "gradient_boosting": run_gradient_boosting,
        "svm": run_svm,
        "random_forest": run_random_forest,
    }
    model_results = {}
    for model_name in args.models:
        started = time.perf_counter()
        model, metrics = runners[model_name](*data)
        model_results[model_name] = metrics
        if not args.no_shap:
            explain_model(
                model,
                model_name,
                X_train,
                X_test,
                args.shap_samples,
                args.shap_background,
            )
        elapsed = time.perf_counter() - started
        print(f"Finished {model_name} in {elapsed:.1f} seconds.", flush=True)

    if not args.no_plots:
        plot_model_metrics(model_results)


if __name__ == "__main__":
    main()
