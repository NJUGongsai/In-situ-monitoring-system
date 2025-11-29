"""
Train composition classification models from a feature CSV.

Usage:
    python -m paper_pipeline.model_classification --input features.csv --output results_dir
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")


COLUMN_MAPPING: Dict[str, str] = {
    "浓度": "Concentration",
    "湿度": "Humidity",
    "温度": "Temperature",
    "Peak Amplitude": "PeakAmplitude",
    "Root Mean Square": "RootMeanSquare",
    "Crest Factor": "CrestFactor",
    "Skewness": "Skewness",
    "Kurtosis": "Kurtosis",
    "Dominant Frequency": "DominantFrequency",
    "Bandwidth": "Bandwidth",
    "Spectral Centroid": "SpectralCentroid",
    "回波衰减率": "EchoAttenuation",
    "Echo Attenuation": "EchoAttenuation",
}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV with a couple of fallback encodings."""
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise SystemExit(f"Failed to read CSV with common encodings: {path}")


def rename_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.rename(columns=COLUMN_MAPPING)
    for drop_col in ("Rise Time", "Pulse Width", "FileName"):
        if drop_col in renamed.columns:
            renamed = renamed.drop(columns=[drop_col])
    return renamed


def prepare_features(
    df: pd.DataFrame, target_col: str
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler, LabelEncoder]:
    if target_col not in df.columns:
        raise SystemExit(f"Target column '{target_col}' not found in data columns: {list(df.columns)}")

    X = df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise SystemExit("No numeric feature columns available after filtering.")
    X_numeric = X[numeric_cols]

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=numeric_cols)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col])
    return X_scaled, y, scaler, label_encoder


def train_models(X_train, y_train):
    models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def evaluate_models(models, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "F1": report["weighted avg"]["f1-score"],
                "Precision": report["weighted avg"]["precision"],
                "Recall": report["weighted avg"]["recall"],
            }
        )
    return pd.DataFrame(rows)


def feature_importances(models, X, y) -> Dict[str, pd.DataFrame]:
    importance = {}
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        else:
            perm = permutation_importance(model, X, y, n_repeats=10, random_state=42)
            values = perm.importances_mean
        importance[name] = (
            pd.DataFrame({"Feature": X.columns, "Importance": values})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
    return importance


def save_confusion_matrix(model, X_test, y_test, labels, out_path: Path) -> None:
    cm = confusion_matrix(y_test, model.predict(X_test))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_dataset(input_path)
    df = rename_and_clean(df_raw)
    X, y, scaler, label_encoder = prepare_features(df, args.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    models = train_models(X_train, y_train)
    results_df = evaluate_models(models, X_test, y_test)
    print("\nModel performance:")
    print(results_df)
    results_df.to_csv(output_dir / "model_performance.csv", index=False)

    importances = feature_importances(models, X_test, y_test)
    for name, imp_df in importances.items():
        imp_df.to_csv(output_dir / f"{name}_feature_importance.csv", index=False)

    # Save artifacts
    for name, model in models.items():
        joblib.dump(model, output_dir / f"{name}.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")

    # Confusion matrix for the best accuracy model
    best_name = results_df.sort_values("Accuracy", ascending=False)["Model"].iloc[0]
    best_model = models[best_name]
    save_confusion_matrix(
        best_model,
        X_test,
        y_test,
        labels=label_encoder.classes_,
        out_path=output_dir / f"{best_name}_confusion_matrix.png",
    )

    # Persist reports in JSON for reproducibility
    reports = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        reports[name] = classification_report(y_test, y_pred, output_dict=True)
    with open(output_dir / "classification_reports.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)

    print(f"\nArtifacts saved to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train composition classification models using tabular features."
    )
    parser.add_argument("--input", required=True, help="Input feature CSV file.")
    parser.add_argument("--output", required=True, help="Directory to save models and reports.")
    parser.add_argument(
        "--target",
        default="组分",
        help="Name of the target column to classify (default: 组分).",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed for splits and models."
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
