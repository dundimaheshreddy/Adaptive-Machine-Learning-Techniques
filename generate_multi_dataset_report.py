#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from adaptive_phishing_detection import apply_pda_pruning, engineer_features, load_csv_data


def print_section(title: str) -> None:
    line = "=" * 96
    print(f"\n{line}\n{title}\n{line}")


def table_to_terminal(df: pd.DataFrame, float_decimals: int = 4) -> str:
    view = df.copy()
    float_cols = view.select_dtypes(include=["float64", "float32"]).columns
    if len(float_cols) > 0:
        view[float_cols] = view[float_cols].round(float_decimals)
    return view.to_string(index=False)


def terminal_bar(value: float, width: int = 40, char: str = "#") -> str:
    value = max(0.0, min(1.0, float(value)))
    filled = int(round(value * width))
    return char * filled + "." * (width - filled)


def print_ascii_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    width: int = 40,
    char: str = "#",
) -> None:
    print(f"\n{title}")
    for label, value in zip(labels, values):
        print(f"{label:<24} |{terminal_bar(value, width=width, char=char)}| {value:.4f}")


def print_ascii_train_test_chart(comparison: pd.DataFrame) -> None:
    print("\nASCII Graph: Train vs Test Accuracy")
    for _, row in comparison.iterrows():
        model = str(row["Model"])
        train_acc = float(row["Train Accuracy"])
        test_acc = float(row["Test Accuracy"])
        print(f"\n{model}")
        print(f"  Train |{terminal_bar(train_acc, width=36, char='=')}| {train_acc:.4f}")
        print(f"  Test  |{terminal_bar(test_acc, width=36, char='*')}| {test_acc:.4f}")


def print_ascii_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> None:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    print("\nASCII Confusion Matrix (rows=actual, cols=predicted)")
    print("                 Pred Legit   Pred Phish")
    print(f"Actual Legit      {tn:>9}   {fp:>10}")
    print(f"Actual Phish      {fn:>9}   {tp:>10}")


def get_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall_phishing": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def rule_based_baseline(X: pd.DataFrame) -> np.ndarray:
    risk_score = (
        (X["url_length"] >= 60).astype(int)
        + (X["script_presence"] >= 1).astype(int)
        + (X["domain_age"] <= 0).astype(int)
        + (X["having_ip_address"] == -1).astype(int)
        + (X["prefix_suffix"] == -1).astype(int)
    )
    return (risk_score >= 2).astype(int).values


def save_dataset_plots(
    out_dir: Path,
    comparison: pd.DataFrame,
    cv_df: pd.DataFrame,
    fi: pd.DataFrame,
    best_name: str,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
) -> None:
    # Plot 1: test accuracy by model
    plt.figure(figsize=(10, 5))
    plt.bar(comparison["Model"], comparison["Test Accuracy"])
    plt.ylim(0, 1.0)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Test Accuracy")
    plt.title("Model Performance Comparison (Test Accuracy)")
    plt.tight_layout()
    plt.savefig(out_dir / "model_test_accuracy_comparison.png", dpi=160)
    plt.close()

    # Plot 2: train vs test
    x = np.arange(len(comparison))
    width = 0.35
    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, comparison["Train Accuracy"], width, label="Train")
    plt.bar(x + width / 2, comparison["Test Accuracy"], width, label="Test")
    plt.xticks(x, comparison["Model"], rotation=30, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Overfitting / Underfitting Check")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "train_test_accuracy_gap.png", dpi=160)
    plt.close()

    # Plot 3: CV means
    plt.figure(figsize=(9, 5))
    plt.bar(cv_df["Model"], cv_df["CV Accuracy Mean"])
    plt.ylim(0, 1.0)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Mean CV Accuracy")
    plt.title("Cross-Validation Accuracy by Model")
    plt.tight_layout()
    plt.savefig(out_dir / "cross_validation_accuracy.png", dpi=160)
    plt.close()

    # Plot 4: feature importance
    top_fi = fi.head(10).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top_fi["Feature"], top_fi["Importance"])
    plt.title(f"Feature Importance ({best_name})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance_top10.png", dpi=160)
    plt.close()

    # Plot 5: confusion matrix best model
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred_best,
        display_labels=["legitimate", "phishing"],
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_best_model.png", dpi=160)
    plt.close()


def evaluate_dataset(dataset_name: str, dataset_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_csv_data(dataset_path, chunk_size=None)
    df = apply_pda_pruning(df_raw)
    X, y = engineer_features(df)
    if y.nunique() < 2:
        raise ValueError(f"{dataset_name}: target has only one class after preprocessing.")

    dataset_summary = pd.DataFrame(
        {
            "Metric": [
                "Rows_after_pruning",
                "Features_count",
                "Phishing_class_count",
                "Legitimate_class_count",
                "Phishing_ratio",
                "Legitimate_ratio",
            ],
            "Value": [
                len(df),
                X.shape[1],
                int((y == 1).sum()),
                int((y == 0).sum()),
                float((y == 1).mean()),
                float((y == 0).mean()),
            ],
        }
    )
    dataset_summary.to_csv(out_dir / "dataset_summary.csv", index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Rule-Based Baseline": None,
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "KNN": KNeighborsClassifier(n_neighbors=9),
    }

    rows = []
    trained = {}
    for name, model in models.items():
        if name == "Rule-Based Baseline":
            train_pred = rule_based_baseline(X_train)
            test_pred = rule_based_baseline(X_test)
        else:
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            trained[name] = model

        train_m = get_metrics(y_train, train_pred)
        test_m = get_metrics(y_test, test_pred)
        rows.append(
            {
                "Model": name,
                "Train Accuracy": train_m["Accuracy"],
                "Test Accuracy": test_m["Accuracy"],
                "Train F1": train_m["F1_weighted"],
                "Test F1": test_m["F1_weighted"],
                "Train Recall phishing": train_m["Recall_phishing"],
                "Test Recall phishing": test_m["Recall_phishing"],
                "Gap (Train-Test Accuracy)": train_m["Accuracy"] - test_m["Accuracy"],
            }
        )

    comparison = pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False)
    comparison.to_csv(out_dir / "model_performance_comparison.csv", index=False)

    best_ml_row = comparison[comparison["Model"] != "Rule-Based Baseline"].iloc[0]
    best_model_name = best_ml_row["Model"]
    best_model = trained[best_model_name]

    min_class_count = int(y.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError(f"{dataset_name}: not enough samples per class for cross-validation.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_rows = []
    for name, model in trained.items():
        acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        f1w = cross_val_score(model, X, y, cv=cv, scoring="f1_weighted")
        cv_rows.append(
            {
                "Model": name,
                "CV Accuracy Mean": acc.mean(),
                "CV Accuracy Std": acc.std(),
                "CV F1 Mean": f1w.mean(),
                "CV F1 Std": f1w.std(),
                "CV Folds": n_splits,
            }
        )
    cv_df = pd.DataFrame(cv_rows).sort_values("CV Accuracy Mean", ascending=False)
    cv_df.to_csv(out_dir / "cross_validation_results.csv", index=False)

    if hasattr(best_model, "feature_importances_"):
        fi = pd.DataFrame(
            {
                "Feature": X.columns,
                "Importance": best_model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
    else:
        coefs = np.abs(best_model.coef_).mean(axis=0)
        fi = pd.DataFrame({"Feature": X.columns, "Importance": coefs}).sort_values(
            "Importance", ascending=False
        )
    fi.to_csv(out_dir / "feature_importance.csv", index=False)

    y_pred_best = best_model.predict(X_test)
    save_dataset_plots(
        out_dir=out_dir,
        comparison=comparison,
        cv_df=cv_df,
        fi=fi,
        best_name=best_model_name,
        y_test=y_test,
        y_pred_best=y_pred_best,
    )

    baseline_acc = float(
        comparison.loc[comparison["Model"] == "Rule-Based Baseline", "Test Accuracy"].iloc[0]
    )
    best_ml_acc = float(best_ml_row["Test Accuracy"])
    best_cv_row = cv_df.iloc[0]
    top_feature = fi.iloc[0]

    response = {
        "dataset_name": dataset_name,
        "dataset_path": str(dataset_path),
        "rows_after_pruning": int(len(df)),
        "phishing_ratio": float((y == 1).mean()),
        "best_ml_model": best_model_name,
        "best_ml_test_accuracy": best_ml_acc,
        "baseline_test_accuracy": baseline_acc,
        "ml_uplift_over_baseline": best_ml_acc - baseline_acc,
        "best_cv_model": str(best_cv_row["Model"]),
        "best_cv_accuracy_mean": float(best_cv_row["CV Accuracy Mean"]),
        "best_cv_accuracy_std": float(best_cv_row["CV Accuracy Std"]),
        "top_feature": str(top_feature["Feature"]),
        "top_feature_importance": float(top_feature["Importance"]),
    }
    (out_dir / "dataset_response.json").write_text(json.dumps(response, indent=2), encoding="utf-8")

    # Print screenshot-ready terminal output blocks.
    print_section(f"DATASET: {dataset_name}")
    print(f"Source CSV: {dataset_path}")
    print(f"Output folder: {out_dir}")

    print("\n[1] Dataset Summary")
    print(table_to_terminal(dataset_summary))

    print("\n[2] Model Performance Comparison")
    cmp_view = comparison[
        [
            "Model",
            "Train Accuracy",
            "Test Accuracy",
            "Train F1",
            "Test F1",
            "Gap (Train-Test Accuracy)",
        ]
    ]
    print(table_to_terminal(cmp_view))

    print("\n[3] Cross-Validation Results")
    print(table_to_terminal(cv_df))

    print("\n[4] Feature Importance (Top 10)")
    print(table_to_terminal(fi.head(10)))

    print("\n[5] Key Result Lines")
    print(
        f"Best ML model: {response['best_ml_model']} | Test Accuracy: {response['best_ml_test_accuracy']:.4f}"
    )
    print(
        f"Baseline Test Accuracy: {response['baseline_test_accuracy']:.4f} | ML Uplift: {response['ml_uplift_over_baseline']:+.4f}"
    )
    print(
        f"Best CV model: {response['best_cv_model']} | CV Mean: {response['best_cv_accuracy_mean']:.4f} | CV Std: {response['best_cv_accuracy_std']:.4f}"
    )

    # Terminal "graph" output for screenshot capture in notebooks/terminal logs.
    print("\n[6] ASCII Graphs (Terminal-Friendly)")
    print_ascii_bar_chart(
        "ASCII Graph: Model Test Accuracy",
        labels=comparison["Model"].astype(str).tolist(),
        values=comparison["Test Accuracy"].astype(float).tolist(),
        width=42,
        char="#",
    )
    print_ascii_train_test_chart(comparison)
    print_ascii_bar_chart(
        "ASCII Graph: Cross-Validation Mean Accuracy",
        labels=cv_df["Model"].astype(str).tolist(),
        values=cv_df["CV Accuracy Mean"].astype(float).tolist(),
        width=42,
        char="+",
    )
    top_fi = fi.head(10).copy()
    if not top_fi.empty:
        max_imp = float(top_fi["Importance"].max())
        scaled_vals = (
            (top_fi["Importance"] / max_imp).astype(float).tolist() if max_imp > 0 else [0.0] * len(top_fi)
        )
        print_ascii_bar_chart(
            "ASCII Graph: Feature Importance (scaled to top feature = 1.0)",
            labels=top_fi["Feature"].astype(str).tolist(),
            values=scaled_vals,
            width=42,
            char=">",
        )
    print_ascii_confusion_matrix(y_test, y_pred_best)

    return response


def build_report(responses: list[dict], report_path: Path) -> None:
    by_name = {r["dataset_name"]: r for r in responses}

    lines = [
        "# Adaptive Phishing Detection: Multi-Dataset Results and Comparative Analysis",
        "",
        "## 1. Introduction to Results and Evaluation",
        "",
        "This report evaluates phishing detection performance using a consistent machine-learning pipeline across three datasets.",
        "The analysis focuses on model comparison, baseline uplift, generalisation, and practical deployment interpretation.",
        "",
        "## 2. Experimental Design and Rationale",
        "",
        "The same design was applied to each dataset:",
        "- Rule-based baseline plus five ML models (Logistic Regression, Decision Tree, Random Forest, SVM, KNN)",
        "- Stratified train-test split with weighted metrics",
        "- Cross-validation stability checks",
        "- Feature-importance explainability for the best ML model",
        "",
        "## 3. Dataset Coverage",
        "",
    ]

    for r in responses:
        lines.append(
            f"- {r['dataset_name']}: rows after pruning={r['rows_after_pruning']}, phishing ratio={r['phishing_ratio']:.4f}"
        )

    lines.extend(
        [
            "",
            "## 4. Empirical Evaluation Across Three Datasets",
            "",
            "The pipeline was executed independently for each dataset and artifacts were stored in dedicated output folders.",
            "",
            "## 5. Test Performance Comparison",
            "",
        ]
    )

    for r in responses:
        lines.append(
            f"- {r['dataset_name']}: best ML={r['best_ml_model']} ({r['best_ml_test_accuracy']:.4f}), baseline={r['baseline_test_accuracy']:.4f}, uplift={r['ml_uplift_over_baseline']:+.4f}"
        )

    lines.extend(
        [
            "",
            "### 5.1 Best ML model by dataset (test accuracy)",
            "",
        ]
    )
    for r in responses:
        lines.append(f"- {r['dataset_name']}: {r['best_ml_model']} = {r['best_ml_test_accuracy']:.4f}")

    lines.extend(
        [
            "",
            "### 5.2 Baseline vs ML uplift",
            "",
        ]
    )
    for r in responses:
        lines.append(
            f"- {r['dataset_name']}: {r['baseline_test_accuracy']:.4f} -> {r['best_ml_test_accuracy']:.4f} ({r['ml_uplift_over_baseline']:+.4f})"
        )

    lines.extend(
        [
            "",
            "## 6. Cross-Validation Stability",
            "",
        ]
    )
    for r in responses:
        lines.append(
            f"- {r['dataset_name']}: best CV model={r['best_cv_model']}, mean={r['best_cv_accuracy_mean']:.4f}, std={r['best_cv_accuracy_std']:.4f}"
        )

    lines.extend(
        [
            "",
            "## 7. Feature Importance Patterns",
            "",
        ]
    )
    for r in responses:
        lines.append(
            f"- {r['dataset_name']}: top feature={r['top_feature']} ({r['top_feature_importance']:.4f})"
        )

    lines.extend(
        [
            "",
            "## 8. Generalisation and Overfitting Discussion",
            "",
            "Train-test gap and cross-validation jointly indicate that model ranking changes by dataset context.",
            "This supports a deployment strategy based on stability and maintainability, not model complexity alone.",
            "",
            "## 9. Salesforce Architectural Interpretation",
            "",
            "Model outputs can be mapped to triage and risk scoring, Flow-based escalation rules, and dashboard monitoring.",
            "The best model should be selected per environment with periodic champion-challenger reevaluation.",
            "",
            "## 10. KPI Linkage (Evidence-Based)",
            "",
            "Predictive uplift over baseline indicates potential KPI gains in:",
            "- phishing catch-rate and reduced missed attacks",
            "- faster handling of high-risk items",
            "- improved analyst productivity via better prioritisation",
            "",
            "## 11. Limitations and Critical Reflection",
            "",
            "- Datasets differ in label conventions and feature density.",
            "- Performance still depends on feature quality and class balance.",
            "- Future work should add temporal validation and cost-sensitive tuning.",
            "",
            "## 12. Final Comparative Conclusion",
            "",
            "Across all three datasets, the framework consistently benchmarks baseline vs ML and records dataset-specific winners.",
            "The major contribution is an evidence-driven evaluation and reporting workflow that supports practical deployment decisions.",
            "",
            "## 13. Figure Placeholder List",
            "",
            "For each dataset folder, include these figures in the final document:",
            "- model_test_accuracy_comparison.png",
            "- train_test_accuracy_gap.png",
            "- cross_validation_accuracy.png",
            "- feature_importance_top10.png",
            "- confusion_matrix_best_model.png",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    base = Path(__file__).resolve().parent
    datasets = [
        ("UCI Training Dataset", base / "datasets/phishing/uci_training_dataset.csv"),
        ("UCI Website Phishing 379", base / "datasets/phishing/uci_website_phishing_379.csv"),
        ("UCI Training Binary 0-1", base / "datasets/phishing/uci_training_dataset_binary01.csv"),
    ]

    out_root = base / "outputs/multi_dataset"
    out_root.mkdir(parents=True, exist_ok=True)

    responses: list[dict] = []
    for dataset_name, dataset_path in datasets:
        dataset_slug = dataset_path.stem
        dataset_out = out_root / dataset_slug
        response = evaluate_dataset(dataset_name, dataset_path, dataset_out)
        responses.append(response)
        print(
            f"{dataset_name}: best={response['best_ml_model']} ({response['best_ml_test_accuracy']:.4f}), uplift={response['ml_uplift_over_baseline']:+.4f}"
        )

    (out_root / "dataset_responses.json").write_text(
        json.dumps(responses, indent=2), encoding="utf-8"
    )
    summary = pd.DataFrame(responses)
    summary.to_csv(out_root / "comparative_summary.csv", index=False)

    build_report(responses, out_root / "final_multi_dataset_report.md")
    print_section("FINAL COMPARATIVE SUMMARY (ALL 3 DATASETS)")
    summary_cols = [
        "dataset_name",
        "best_ml_model",
        "best_ml_test_accuracy",
        "baseline_test_accuracy",
        "ml_uplift_over_baseline",
        "best_cv_model",
        "best_cv_accuracy_mean",
        "top_feature",
    ]
    print(table_to_terminal(summary[summary_cols]))
    print(f"Saved outputs to: {out_root}")


if __name__ == "__main__":
    main()
