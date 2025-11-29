"""
Train concentration regression models from a feature CSV.

Usage:
    python -m paper_pipeline.model_concentration --input features.csv --output results_dir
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

matplotlib.use("Agg")

try:
    import xgboost as xgb  # type: ignore

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


def load_dataset(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise SystemExit(f"Failed to read CSV with common encodings: {path}")


def prepare_features(
    df: pd.DataFrame, target_col: str
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    if target_col not in df.columns:
        raise SystemExit(f"Target column '{target_col}' not found.")

    X = df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise SystemExit("No numeric feature columns found.")
    X_numeric = X[numeric_cols]

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=numeric_cols)
    y = df[target_col].to_numpy()
    return X_scaled, y, scaler


def build_models(random_state: int):
    models = {
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, random_state=random_state, n_jobs=-1
        ),
        "SVR": SVR(kernel="rbf", C=10.0, epsilon=0.1),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            random_state=random_state,
            early_stopping_rounds=10,
            n_jobs=-1,
        )
    return models


def evaluate_model(model, X_train, X_test, y_train, y_test) -> Dict[str, float]:
    if hasattr(model, "eval_set"):
        # XGBoost supports evaluation sets directly
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    else:
        model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "R2": r2_score(y_test, preds),
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": mean_squared_error(y_test, preds, squared=False),
    }


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(input_path)
    X, y, scaler = prepare_features(df, args.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    models = build_models(args.random_state)
    metrics = {}
    for name, model in models.items():
        print(f"Training {name} ...")
        metrics[name] = evaluate_model(model, X_train, X_test, y_train, y_test)
        joblib.dump(model, output_dir / f"{name}.joblib")

    metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
    print("\nModel metrics:")
    print(metrics_df)
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)
    joblib.dump(scaler, output_dir / "scaler.joblib")

    # SHAP analysis for tree models if available
    if SHAP_AVAILABLE:
        for name, model in models.items():
            if name not in {"DecisionTree", "RandomForest", "XGBoost"}:
                continue
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                shap.summary_plot(
                    shap_values,
                    X_test,
                    show=False,
                    plot_type="bar",
                    feature_names=X_test.columns,
                )
                plt.title(f"SHAP Feature Importance ({name})")
                plt.tight_layout()
                plt.savefig(output_dir / f"{name}_shap_importance.png", dpi=300)
                plt.close()
            except Exception as exc:
                print(f"Skipping SHAP for {name}: {exc}")

    # Save predictions for the best R2 model
    best_name = metrics_df.sort_values("R2", ascending=False)["Model"].iloc[0]
    best_model = joblib.load(output_dir / f"{best_name}.joblib")
    preds = best_model.predict(X_test)
    pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv(
        output_dir / f"{best_name}_predictions.csv", index=False
    )

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\nArtifacts saved to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train concentration regression models using tabular features."
    )
    parser.add_argument("--input", required=True, help="Input feature CSV file.")
    parser.add_argument("--output", required=True, help="Directory to save models and reports.")
    parser.add_argument(
        "--target", default="Concentration", help="Name of the target column (default: Concentration)."
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed for splits and models."
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
