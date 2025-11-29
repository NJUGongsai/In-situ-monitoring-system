"""
Multi-task CNN for simultaneous concentration and viscosity classification.

Usage:
    python -m paper_pipeline.model_viscosity --input <signal_dir> --viscosity-excel <path> --output <results_dir>
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical

matplotlib.use("Agg")


def load_viscosity_dict(excel_path: Path) -> Dict[str, List[float]]:
    df = pd.read_excel(excel_path)
    required = {"Concentration", "Viscosity1", "Viscosity2", "Viscosity3"}
    if not required.issubset(set(df.columns)):
        raise SystemExit(f"Excel must contain columns: {required}")
    mapping = {}
    for _, row in df.iterrows():
        conc = str(row["Concentration"])
        mapping[conc] = [row["Viscosity1"], row["Viscosity2"], row["Viscosity3"]]
    return mapping


def read_signal(file_path: Path, skiprows: int, encoding: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(file_path, skiprows=skiprows, header=None, encoding=encoding)
    if df.shape[1] < 3:
        raise ValueError(f"{file_path} has fewer than 3 columns.")
    time = df.iloc[:, 1].astype(float).to_numpy()
    voltage = df.iloc[:, 2].astype(float).to_numpy()
    if len(time) != len(voltage):
        raise ValueError(f"{file_path} time/voltage length mismatch.")
    return time, voltage


def load_signals(data_dir: Path, skiprows: int, encoding: str) -> Tuple[List[np.ndarray], List[str], List[str]]:
    signals: List[np.ndarray] = []
    conc_labels: List[str] = []
    filenames: List[str] = []
    for file_path in sorted(data_dir.glob("*.csv")):
        parts = file_path.stem.split("_")
        if len(parts) < 3:
            continue
        conc = parts[2]
        try:
            time, voltage = read_signal(file_path, skiprows, encoding)
        except Exception:
            continue
        stacked = np.stack([voltage, time], axis=-1)
        signals.append(stacked)
        conc_labels.append(conc)
        filenames.append(file_path.name)
    return signals, conc_labels, filenames


def assign_viscosity(
    conc_labels: List[str],
    viscosity_dict: Dict[str, List[float]],
) -> List[str]:
    viscosity_labels: List[str] = []
    counts: Dict[str, int] = {}
    for conc in conc_labels:
        counts[conc] = counts.get(conc, 0) + 1
        idx = (counts[conc] - 1) % 3  # cycle through the three viscosity values
        vis_values = viscosity_dict.get(conc)
        if not vis_values:
            raise ValueError(f"No viscosity data for concentration {conc}")
        viscosity_labels.append(str(vis_values[idx]))
    return viscosity_labels


def process_sequences(signals: List[np.ndarray], target_len: int, num_features: int) -> np.ndarray:
    processed = []
    for sig in signals:
        length = sig.shape[0]
        if length > target_len:
            step = max(1, round(length / target_len))
            sig = sig[::step]
        if sig.shape[0] > target_len:
            sig = sig[:target_len]
        if sig.shape[0] < target_len:
            pad = np.zeros((target_len - sig.shape[0], num_features))
            sig = np.concatenate([sig, pad], axis=0)
        processed.append(sig)
    return np.array(processed)


def normalize_features(data: np.ndarray) -> np.ndarray:
    """Standardize each feature across all samples and time steps."""
    num_samples, seq_len, num_features = data.shape
    scaled = np.zeros_like(data)
    for i in range(num_features):
        feature_flat = data[:, :, i].reshape(num_samples * seq_len, 1)
        scaler = StandardScaler()
        scaled_feature = scaler.fit_transform(feature_flat).reshape(num_samples, seq_len)
        scaled[:, :, i] = scaled_feature
    return scaled


def build_model(input_shape, num_conc, num_vis):
    reg = tf.keras.regularizers.l2(0.001)
    inputs = Input(shape=input_shape, name="input")

    x = Conv1D(32, 10, activation="relu", padding="same", kernel_regularizer=reg)(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.4)(x)

    x = Conv1D(64, 10, activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.4)(x)

    x = Flatten()(x)
    x = Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    out_conc = Dense(num_conc, activation="softmax", name="concentration")(x)
    out_vis = Dense(num_vis, activation="softmax", name="viscosity")(x)

    model = Model(inputs=inputs, outputs=[out_conc, out_vis])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run(args: argparse.Namespace) -> None:
    data_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    vis_excel = Path(args.viscosity_excel).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    signals, conc_labels, filenames = load_signals(data_dir, args.skiprows, args.encoding)
    if not signals:
        raise SystemExit(f"No valid CSV files found in {data_dir}")

    viscosity_dict = load_viscosity_dict(vis_excel)
    viscosity_labels = assign_viscosity(conc_labels, viscosity_dict)

    lengths = [s.shape[0] for s in signals]
    seq_len = args.sequence_length or int(np.percentile(lengths, 95))
    print(f"Using sequence length: {seq_len}")

    X = process_sequences(signals, seq_len, num_features=2)
    X = normalize_features(X)

    le_conc = LabelEncoder()
    y_conc_int = le_conc.fit_transform(conc_labels)
    le_vis = LabelEncoder()
    y_vis_int = le_vis.fit_transform(viscosity_labels)

    y_conc = to_categorical(y_conc_int, num_classes=len(le_conc.classes_))
    y_vis = to_categorical(y_vis_int, num_classes=len(le_vis.classes_))

    stratify_labels = y_conc_int if len(np.unique(y_conc_int)) > 1 else None
    X_train, X_test, y_conc_train, y_conc_test, y_vis_train, y_vis_test = train_test_split(
        X,
        y_conc,
        y_vis,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify_labels,
    )

    model = build_model((seq_len, 2), num_conc=len(le_conc.classes_), num_vis=len(le_vis.classes_))
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        X_train,
        [y_conc_train, y_vis_train],
        validation_split=args.val_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    test_results = model.evaluate(X_test, [y_conc_test, y_vis_test], verbose=1)
    print(f"Test results: {dict(zip(model.metrics_names, test_results))}")

    model.save(output_dir / "multi_task_model.keras")
    np.save(output_dir / "label_encoder_concentration.npy", le_conc.classes_)
    np.save(output_dir / "label_encoder_viscosity.npy", le_vis.classes_)

    # Plot training curves
    plt.figure(figsize=(12, 6))
    plt.plot(history.history.get("loss", []), label="train_loss")
    if history.history.get("val_loss"):
        plt.plot(history.history.get("val_loss"), label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_curve.png", dpi=300)
    plt.close()

    print(f"Artifacts saved to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-task CNN for concentration and viscosity.")
    parser.add_argument("--input", required=True, help="Directory with raw signal CSV files.")
    parser.add_argument("--viscosity-excel", required=True, help="Excel file containing viscosity data.")
    parser.add_argument("--output", required=True, help="Directory to save the trained model and artifacts.")
    parser.add_argument("--sequence-length", type=int, default=None, help="Optional fixed sequence length.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split ratio from training data.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Max training epochs.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--skiprows", type=int, default=3, help="CSV header rows to skip.")
    parser.add_argument("--encoding", default="gbk", help="Encoding for CSV files.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
