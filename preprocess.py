"""
Preprocess raw signal CSV files by renaming, peak checking, and moving.

Usage:
    python preprocess.py --input <input_dir> --output <output_dir>

Rules:
- Rename files to <input_dir_name>_<number>.csv in the output directory.
- Keep only files whose first peak time falls inside [0.18, 0.21] seconds.
"""
import argparse
import shutil
from pathlib import Path
from typing import Tuple

from .common import (
    first_peak_passes_window,
    iter_csv_files,
    read_signal_csv,
)


def rename_template(base: str, index: int) -> str:
    return f"{base}_{index:04d}.csv"


def process_file(
    file_path: Path,
    output_dir: Path,
    base_name: str,
    index: int,
    peak_window: Tuple[float, float],
    skiprows: int,
    encoding: str,
    mode: str,
) -> Tuple[bool, str]:
    """Process a single CSV: check peak window and move/copy if passing."""
    time, voltage = read_signal_csv(file_path, skiprows=skiprows, encoding=encoding)
    ok, peak_time = first_peak_passes_window(time, voltage, peak_window)
    if not ok:
        return False, f"first peak at {peak_time} outside window"

    new_name = rename_template(base_name, index)
    dest = output_dir / new_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if mode == "move":
        shutil.move(str(file_path), dest)
    else:
        shutil.copy2(file_path, dest)
    return True, f"kept (peak={peak_time:.4f}s)"


def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = iter_csv_files(input_dir)
    if not files:
        raise SystemExit(f"No CSV files found in {input_dir}")

    peak_window = (args.peak_min, args.peak_max)
    base_name = input_dir.name.replace(" ", "_")

    kept = 0
    skipped = 0
    for idx, file_path in enumerate(files, start=1):
        try:
            ok, msg = process_file(
                file_path=file_path,
                output_dir=output_dir,
                base_name=base_name,
                index=idx,
                peak_window=peak_window,
                skiprows=args.skiprows,
                encoding=args.encoding,
                mode=args.mode,
            )
            if ok:
                kept += 1
            else:
                skipped += 1
            print(f"[{file_path.name}] {msg}")
        except Exception as exc:
            skipped += 1
            print(f"[{file_path.name}] error: {exc}")

    total = kept + skipped
    print(
        f"\nFinished. total={total}, kept={kept}, skipped={skipped}, "
        f"output_dir={output_dir}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rename, check peak window, and move/copy valid CSV files."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing raw CSV files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory to write filtered and renamed CSV files.",
    )
    parser.add_argument(
        "--peak-min",
        type=float,
        default=0.18,
        help="Minimum allowed time (seconds) for the first peak.",
    )
    parser.add_argument(
        "--peak-max",
        type=float,
        default=0.21,
        help="Maximum allowed time (seconds) for the first peak.",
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
    parser.add_argument(
        "--mode",
        choices=["move", "copy"],
        default="move",
        help="Whether to move (default) or copy files that pass the check.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
