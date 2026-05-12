#!/usr/bin/env python3


from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


DATASET_COLUMNS = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report",
    "Result",
]

REQUIRED_COLUMNS = [
    "URL_Length",
    "Result",
]

CANONICAL_COLUMN_ALIASES = {
    "having_ip_address": "having_IP_Address",
    "url_length": "URL_Length",
    "shortining_service": "Shortining_Service",
    "having_at_symbol": "having_At_Symbol",
    "double_slash_redirecting": "double_slash_redirecting",
    "prefix_suffix": "Prefix_Suffix",
    "having_sub_domain": "having_Sub_Domain",
    "sslfinal_state": "SSLfinal_State",
    "domain_registeration_length": "Domain_registeration_length",
    "favicon": "Favicon",
    "port": "port",
    "https_token": "HTTPS_token",
    "request_url": "Request_URL",
    "url_of_anchor": "URL_of_Anchor",
    "links_in_tags": "Links_in_tags",
    "sfh": "SFH",
    "submitting_to_email": "Submitting_to_email",
    "abnormal_url": "Abnormal_URL",
    "redirect": "Redirect",
    "on_mouseover": "on_mouseover",
    "rightclick": "RightClick",
    "popupwidnow": "popUpWidnow",
    "iframe": "Iframe",
    "age_of_domain": "age_of_domain",
    "dnsrecord": "DNSRecord",
    "web_traffic": "web_traffic",
    "page_rank": "Page_Rank",
    "google_index": "Google_Index",
    "links_pointing_to_page": "Links_pointing_to_page",
    "statistical_report": "Statistical_report",
    "result": "Result",
    "class": "Result",
    "label": "Result",
    "target": "Result",
}


def apply_pda_pruning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove first/last 30 rows to reduce edge noise and stochastic volatility.
    """
    if len(df) <= 60:
        raise ValueError("Need more than 60 records for PDA pruning.")
    return df.iloc[30:-30].copy()


def load_csv_data(csv_path: Path, chunk_size: int | None = None) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    nrows = chunk_size if chunk_size and chunk_size > 0 else None
    df = pd.read_csv(csv_path, nrows=nrows)

    if df.empty:
        raise ValueError("CSV dataset is empty.")

    # Explicit schema mapping to keep transformations reproducible across source variants.
    rename_map: dict[str, str] = {}
    for col in df.columns:
        normalized = col.strip().lower().replace("-", "_").replace(" ", "_")
        canonical = CANONICAL_COLUMN_ALIASES.get(normalized)
        if canonical and canonical != col:
            rename_map[col] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)

    # Normalize expected UCI schema and cast columns to numeric.
    if set(DATASET_COLUMNS).issubset(df.columns):
        df = df[DATASET_COLUMNS].copy()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"CSV does not match required phishing schema. Missing columns: {missing}"
        )

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("CSV contains non-numeric/null values in required columns.")
    return df


def dataset_profile(csv_path: Path) -> dict:
    df = load_csv_data(csv_path, chunk_size=None)
    raw_rows = len(df)
    raw_cols = len(df.columns)
    labels = pd.to_numeric(df["Result"], errors="coerce").dropna()
    label_counts = labels.value_counts().sort_index()
    class_ratio = float(label_counts.min() / label_counts.max()) if len(label_counts) >= 2 else 0.0
    schema_coverage = float(len([c for c in DATASET_COLUMNS if c in df.columns]) / len(DATASET_COLUMNS))

    return {
        "path": str(csv_path),
        "rows": raw_rows,
        "cols": raw_cols,
        "target": "Result",
        "class_counts": {str(k): int(v) for k, v in label_counts.items()},
        "class_ratio": class_ratio,
        "schema_coverage": schema_coverage,
        "labels": sorted([int(v) for v in labels.unique().tolist()]),
    }


def select_best_baseline_dataset(dataset_dir: Path = Path("datasets/phishing")) -> tuple[Path, list[dict]]:
    candidates = sorted(dataset_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV datasets found in {dataset_dir}")

    scored_profiles: list[dict] = []
    for path in candidates:
        profile = dataset_profile(path)
        classes_supported = set(profile["labels"]).issubset({-1, 0, 1})
        class_quality = max(0.0, min(1.0, profile["class_ratio"]))
        scale_score = math.log10(profile["rows"] + 1) / 5.0  # Normalized log scale.
        score = (
            0.45 * profile["schema_coverage"]
            + 0.30 * scale_score
            + 0.15 * class_quality
            + 0.10 * (1.0 if classes_supported else 0.0)
        )
        scored_profiles.append(
            {
                **profile,
                "classes_supported": classes_supported,
                "score": score,
            }
        )

    scored_profiles.sort(key=lambda p: p["score"], reverse=True)
    return Path(scored_profiles[0]["path"]), scored_profiles


def get_numeric_column(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def normalize_target(result_series: pd.Series) -> pd.Series:
    """
    Normalize known phishing labels to binary target:
    - 1 => phishing
    - 0 => legitimate
    """
    result = pd.to_numeric(result_series, errors="coerce")
    if result.isna().any():
        raise ValueError("Result column contains non-numeric/null values.")

    labels = set(result.unique().tolist())
    if labels.issubset({-1, 1}):
        # UCI convention: -1 phishing, +1 legitimate.
        return (result == -1).astype(int)
    if labels.issubset({0, 1}):
        # Common binary convention: 1 phishing, 0 legitimate.
        return result.astype(int)
    if labels.issubset({-1, 0, 1}):
        # Mixed convention: keep strict phishing signal at -1.
        return (result == -1).astype(int)

    raise ValueError(
        f"Unsupported Result labels: {sorted(labels)}. Expected one of [-1,1], [0,1], or [-1,0,1]."
    )


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Feature engineering focused on URL, HTML/script, and domain stability.
    """
    # URL length ordinal mapping from UCI encoding: -1(short), 0(normal), 1(long)
    payload_url_length = get_numeric_column(df, "URL_Length").map({-1: 20, 0: 60, 1: 100}).fillna(60.0)

    # Script presence proxy from multiple HTML/JS related indicators.
    html_script_signals = (
        (get_numeric_column(df, "Request_URL") == -1).astype(int)
        + (get_numeric_column(df, "Iframe") == -1).astype(int)
        + (get_numeric_column(df, "on_mouseover") == -1).astype(int)
        + (get_numeric_column(df, "popUpWidnow") == -1).astype(int)
    )
    script_presence = (html_script_signals > 0).astype(int).astype(float)

    # Domain age proxy from UCI encoding: -1(new/suspicious), 1(older/legit)
    domain_age = get_numeric_column(df, "age_of_domain").map({-1: 0, 1: 1}).fillna(0.0)

    X = pd.DataFrame(
        {
            "url_length": payload_url_length,
            "script_presence": script_presence,
            "domain_age": domain_age,
            # Extra supporting signals from URL/HTML/domain context.
            "having_ip_address": get_numeric_column(df, "having_IP_Address"),
            "prefix_suffix": get_numeric_column(df, "Prefix_Suffix"),
            "ssl_state": get_numeric_column(df, "SSLfinal_State"),
            "sub_domain": get_numeric_column(df, "having_Sub_Domain"),
            "url_of_anchor": get_numeric_column(df, "URL_of_Anchor"),
            "links_in_tags": get_numeric_column(df, "Links_in_tags"),
            "sfh": get_numeric_column(df, "SFH"),
            "web_traffic": get_numeric_column(df, "web_traffic"),
            "google_index": get_numeric_column(df, "Google_Index"),
            "links_pointing_to_page": get_numeric_column(df, "Links_pointing_to_page"),
            "statistical_report": get_numeric_column(df, "Statistical_report"),
        }
    )

    y = normalize_target(df["Result"])
    return X, y


def incremental_update(
    model: RandomForestClassifier,
    X_hist: pd.DataFrame,
    y_hist: pd.Series,
    X_new: pd.DataFrame,
    y_new: pd.Series,
    random_state: int = 42,
) -> Tuple[RandomForestClassifier, pd.DataFrame, pd.Series]:
    """
    Adaptive incremental update:
    1) Append newly observed traffic to historical training memory.
    2) Rebalance with SMOTE.
    3) Grow forest with warm_start to adapt without discarding existing trees.
    """
    X_updated = pd.concat([X_hist, X_new], axis=0, ignore_index=True)
    y_updated = pd.concat([y_hist, y_new], axis=0, ignore_index=True)

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_updated, y_updated)

    model.set_params(n_estimators=model.n_estimators + 100)
    model.fit(X_res, y_res)
    return model, X_updated, y_updated


def save_plots(
    output_dir: Path,
    y_test: pd.Series,
    preds_before: np.ndarray,
    preds_after: np.ndarray,
    metrics_before: dict,
    metrics_after: dict,
    model: RandomForestClassifier,
    feature_names: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_names = ["accuracy", "recall", "f1_score"]
    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, [metrics_before[m] for m in metric_names], width, label="Before")
    plt.bar(x + width / 2, [metrics_after[m] for m in metric_names], width, label="After")
    plt.xticks(x, ["Accuracy", "Recall", "F1-Score"])
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Adaptive Update Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_before_after.png", dpi=140)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds_before, display_labels=["legitimate", "phishing"], ax=axes[0], colorbar=False
    )
    axes[0].set_title("Before Incremental Update")
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds_after, display_labels=["legitimate", "phishing"], ax=axes[1], colorbar=False
    )
    axes[1].set_title("After Incremental Update")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrices.png", dpi=140)
    plt.close()

    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)
    plt.figure(figsize=(10, 6))
    plt.barh(np.array(feature_names)[sorted_idx], importances[sorted_idx], color="#4c78a8")
    plt.xlabel("Feature Importance")
    plt.title("RandomForest Feature Importance (After Update)")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance_after_update.png", dpi=140)
    plt.close()


def run_pipeline(df: pd.DataFrame, output_dir: Path, random_state: int = 42) -> None:
    df = apply_pda_pruning(df)
    X, y = engineer_features(df)
    if y.nunique() < 2:
        raise ValueError(
            "Target column has only one class after preprocessing. Use a dataset with both phishing and legitimate records."
        )

    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # Simulate streaming updates by holding back a recent slice of training data.
    X_base, X_stream, y_base, y_stream = train_test_split(
        X_train_all,
        y_train_all,
        test_size=0.25,
        random_state=random_state,
        stratify=y_train_all,
    )

    smote = SMOTE(random_state=random_state)
    X_base_res, y_base_res = smote.fit_resample(X_base, y_base)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        warm_start=True,
        n_jobs=1,
    )
    model.fit(X_base_res, y_base_res)

    preds_before = model.predict(X_test)
    acc_before = accuracy_score(y_test, preds_before)
    rec_before = recall_score(y_test, preds_before, zero_division=0)
    f1_before = f1_score(y_test, preds_before, zero_division=0)

    model, X_hist, y_hist = incremental_update(
        model=model,
        X_hist=X_base,
        y_hist=y_base,
        X_new=X_stream,
        y_new=y_stream,
        random_state=random_state,
    )

    preds_after = model.predict(X_test)
    acc_after = accuracy_score(y_test, preds_after)
    rec_after = recall_score(y_test, preds_after, zero_division=0)
    f1_after = f1_score(y_test, preds_after, zero_division=0)
    report_after = classification_report(
        y_test, preds_after, target_names=["legitimate", "phishing"]
    )

    metrics_before = {"accuracy": acc_before, "recall": rec_before, "f1_score": f1_before}
    metrics_after = {"accuracy": acc_after, "recall": rec_after, "f1_score": f1_after}
    save_plots(
        output_dir=output_dir,
        y_test=y_test,
        preds_before=preds_before,
        preds_after=preds_after,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        model=model,
        feature_names=list(X.columns),
    )

    print("=== Adaptive Phishing Detection Results ===")
    print(f"Records after PDA pruning: {len(df)}")
    print(f"Training memory size after incremental update: {len(X_hist)}")
    print("")
    print("Before incremental update:")
    print(f"  Accuracy: {acc_before * 100:.2f}%")
    print(f"  Recall (phishing): {rec_before:.4f}")
    print(f"  F1-Score: {f1_before:.4f}")
    print("")
    print("After incremental update:")
    print(f"  Accuracy: {acc_after * 100:.2f}%")
    print(f"  Recall (phishing): {rec_after:.4f}")
    print(f"  F1-Score: {f1_after:.4f}")
    print("")
    print("Classification report after incremental update:")
    print(report_after)
    print(f"Saved plots to: {output_dir.resolve()}")

    if acc_after >= 0.80:
        print("Target check: Accuracy >= 80% achieved.")
    else:
        print("Target check: Accuracy < 80%, tune features/model further.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive phishing detection pipeline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to phishing CSV dataset.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=6000,
        help="Number of rows to load for quick test. Set 0 for full dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/plots"),
        help="Directory where generated plots will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset
    if dataset_path is None:
        dataset_path, profiles = select_best_baseline_dataset()
        print(f"Auto-selected baseline dataset: {dataset_path}")
        print("Baseline selection scores:")
        for profile in profiles:
            print(
                "  - "
                f"{Path(profile['path']).name}: score={profile['score']:.4f}, rows={profile['rows']}, "
                f"cols={profile['cols']}, schema_coverage={profile['schema_coverage']:.3f}, "
                f"class_ratio={profile['class_ratio']:.3f}"
            )

    chunk = None if args.chunk_size == 0 else args.chunk_size
    df = load_csv_data(dataset_path, chunk_size=chunk)
    run_pipeline(df, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
