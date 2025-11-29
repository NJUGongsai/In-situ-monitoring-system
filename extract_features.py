"""
Extract signal features from CSV files and save a combined CSV.

Usage:
    python -m paper_pipeline.extract_features --input <csv_dir> --output <output_path_or_dir>
"""
import argparse
from pathlib import Path
from typing import List

import pandas as pd

from .common import extract_signal_features, iter_csv_files, read_signal_csv


def resolve_output_path(raw_output: str) -> Path:
    target = Path(raw_output).expanduser()
    if target.suffix.lower() != ".csv":
        return target / "extract_features_result.csv"
    return target


def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.input).expanduser().resolve()
    output_path = resolve_output_path(args.output).resolve()
    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    files = iter_csv_files(input_dir)
    if not files:
        raise SystemExit(f"No CSV files found in {input_dir}")

    rows: List[dict] = []
    for file_path in files:
        try:
            time, voltage = read_signal_csv(
                file_path, skiprows=args.skiprows, encoding=args.encoding
            )
            feats = extract_signal_features(
                time,
                voltage,
                file_path=file_path,
                peak_window=(args.peak_min, args.peak_max),
            )
            rows.append(feats)
            print(f"[{file_path.name}] extracted features")
        except Exception as exc:
            print(f"[{file_path.name}] error: {exc}")

    if not rows:
        raise SystemExit("No features were extracted.")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} rows to {output_path}")

    # Small preview
    with pd.option_context("display.max_columns", None):
        print(df.head(min(5, len(df))))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract acoustic signal features from CSV files."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing preprocessed CSV files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV file path or directory.",
    )
    parser.add_argument(
        "--peak-min",
        type=float,
        default=0.18,
        help="Minimum allowed time (seconds) for the first peak when flagging data.",
    )
    parser.add_argument(
        "--peak-max",
        type=float,
        default=0.21,
        help="Maximum allowed time (seconds) for the first peak when flagging data.",
    )
    parser.add_argument(
        "--skiprows",
        type=int,
        default=3,
        help="Number of header rows to skip when reading CSV files.",
    )
    parser.add_argument(
        "--encoding",
        default="gbk",
        help="Encoding used when reading CSV files.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
