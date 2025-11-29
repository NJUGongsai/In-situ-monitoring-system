"""
1D CNN for concentration classification on raw voltage signals.

Usage:
    python -m paper_pipeline.model_cnn --input <signal_dir> --output <results_dir>
"""
import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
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
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

matplotlib.use("Agg")


def read_signal(file_path: Path, skiprows: int, encoding: str) -> np.ndarray:
    df = pd.read_csv(file_path, skiprows=skiprows, header=None, encoding=encoding)
    if df.shape[1] < 3:
        raise ValueError(f"{file_path} has fewer than 3 columns.")
    voltage = df.iloc[:, 2].astype(float).to_numpy()
    return voltage


def load_signals(data_dir: Path, skiprows: int, encoding: str) -> Tuple[List[np.ndarray], List[str]]:
    signals: List[np.ndarray] = []
    labels: List[str] = []
    for file_path in sorted(data_dir.glob("*.csv")):
        parts = file_path.stem.split("_")
        if len(parts) < 3:
            continue
        label = parts[2]
        try:
            voltage = read_signal(file_path, skiprows, encoding)
        except Exception:
            continue
        signals.append(voltage)
        labels.append(label)
    return signals, labels


def pad_or_truncate(signals: List[np.ndarray], target_len: int) -> np.ndarray:
    processed = []
    for sig in signals:
        if len(sig) > target_len:
            sig = sig[:target_len]
        elif len(sig) < target_len:
            pad = np.zeros(target_len - len(sig))
            sig = np.concatenate([sig, pad])
        processed.append(sig)
    return np.array(processed)


def normalize_signals(data: np.ndarray) -> np.ndarray:
    scaled = []
    for sig in data:
        mean = np.mean(sig)
        std = np.std(sig)
        scaled.append((sig - mean) / std if std else sig - mean)
    return np.array(scaled)


def build_model(input_shape, num_classes: int) -> Sequential:
    reg = tf.keras.regularizers.l2(0.001)
    model = Sequential(name="AcousticSignal_1D_CNN")
    model.add(Input(shape=input_shape))
    model.add(Conv1D(32, 10, activation="relu", padding="same", kernel_regularizer=reg))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(2))
    model.add(Dropout(0.4))
    model.add(Conv1D(64, 10, activation="relu", padding="same", kernel_regularizer=reg))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(2))
    model.add(Dropout(0.4))
    model.add(Flatten())
    model.add(Dense(64, activation="relu", kernel_regularizer=reg))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run(args: argparse.Namespace) -> None:
    data_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    signals, labels = load_signals(data_dir, args.skiprows, args.encoding)
    if not signals:
        raise SystemExit(f"No valid CSV files found in {data_dir}")

    lengths = [len(s) for s in signals]
    seq_len = args.sequence_length or int(np.percentile(lengths, 95))
    print(f"Using sequence length: {seq_len}")

    X = pad_or_truncate(signals, seq_len)
    X = normalize_signals(X)

    le = LabelEncoder()
    y_int = le.fit_transform(labels)
    if len(np.unique(y_int)) < 2:
        raise SystemExit("Not enough classes for classification.")

    X = X.reshape(X.shape[0], seq_len, 1)
    y = to_categorical(y_int, num_classes=len(le.classes_))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y_int
    )

    model = build_model((seq_len, 1), num_classes=len(le.classes_))
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=args.val_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test loss={test_loss:.4f}, acc={test_acc:.4f}")

    model.save(output_dir / "concentration_cnn_model.keras")
    np.save(output_dir / "label_encoder.npy", le.classes_)

    # Plot training history
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history.get("accuracy", []), label="train")
    if history.history.get("val_accuracy"):
        plt.plot(history.history.get("val_accuracy"), label="val")
    plt.title("Accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history.get("loss", []), label="train")
    if history.history.get("val_loss"):
        plt.plot(history.history.get("val_loss"), label="val")
    plt.title("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=300)
    plt.close()

    print(f"Artifacts saved to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="1D CNN for concentration classification.")
    parser.add_argument("--input", required=True, help="Directory with raw signal CSV files.")
    parser.add_argument("--output", required=True, help="Directory to save the trained model and artifacts.")
    parser.add_argument("--sequence-length", type=int, default=None, help="Optional fixed sequence length.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split ratio from training data.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=300, help="Max training epochs.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--skiprows", type=int, default=3, help="CSV header rows to skip.")
    parser.add_argument("--encoding", default="gbk", help="Encoding for CSV files.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
