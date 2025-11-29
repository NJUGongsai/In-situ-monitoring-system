import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew


def iter_csv_files(directory: Path) -> List[Path]:
    """Return a sorted list of CSV files under the given directory."""
    return sorted([p for p in Path(directory).iterdir() if p.suffix.lower() == ".csv"])


def read_signal_csv(
    file_path: Path,
    skiprows: int = 3,
    encoding: str = "gbk",
) -> Tuple[np.ndarray, np.ndarray]:
    """Read a signal CSV (time, voltage) and return (time, voltage) arrays."""
    df = pd.read_csv(file_path, skiprows=skiprows, header=None, encoding=encoding)
    if df.shape[1] < 3:
        raise ValueError(f"File {file_path} has fewer than 3 columns.")
    time = df.iloc[:, 1].astype(float).to_numpy()
    voltage = df.iloc[:, 2].astype(float).to_numpy()
    return time, voltage


def parse_concentration_from_name(file_path: Path) -> Optional[float]:
    """Try to parse concentration from filenames like Gram_25_<value>_*.csv."""
    parts = file_path.stem.split("_")
    if len(parts) >= 3:
        try:
            return float(parts[2])
        except ValueError:
            return None
    return None


def compute_sampling_frequency(time: np.ndarray) -> float:
    """Compute sampling frequency assuming (roughly) constant spacing."""
    if time is None or len(time) < 2:
        return math.nan
    diffs = np.diff(time)
    if np.any(diffs <= 0):
        return math.nan
    return float(1.0 / np.mean(diffs))


def first_peak_time(
    time: np.ndarray,
    signal: np.ndarray,
    prominence_ratio: float = 0.05,
    height_ratio: float = 0.05,
) -> Optional[float]:
    """Return the time of the first significant peak in |signal|."""
    if time is None or signal is None or len(time) == 0 or len(signal) == 0:
        return None
    abs_signal = np.abs(signal)
    peak_height = np.max(abs_signal) * height_ratio
    peak_prominence = np.max(abs_signal) * prominence_ratio
    peaks, _ = find_peaks(abs_signal, height=peak_height, prominence=peak_prominence)
    idx = int(peaks[0]) if len(peaks) else int(np.argmax(abs_signal))
    return float(time[idx]) if idx < len(time) else None


def first_peak_passes_window(
    time: np.ndarray,
    signal: np.ndarray,
    window: Tuple[float, float],
) -> Tuple[bool, Optional[float]]:
    """Check whether the first peak time falls inside the given window."""
    peak_t = first_peak_time(time, signal)
    if peak_t is None or math.isnan(peak_t):
        return False, None
    min_t, max_t = window
    return min_t <= peak_t <= max_t, peak_t


def _safe_stat(func, data: np.ndarray) -> float:
    try:
        return float(func(data))
    except Exception:
        return math.nan


def extract_signal_features(
    time: np.ndarray,
    signal: np.ndarray,
    file_path: Path,
    peak_window: Tuple[float, float] = (0.18, 0.21),
) -> Dict[str, float]:
    """Extract a set of time/frequency domain features from a signal."""
    features: Dict[str, float] = {}
    abs_signal = np.abs(signal)
    peak_amp = float(np.max(abs_signal)) if len(abs_signal) else math.nan
    rms = float(np.sqrt(np.mean(signal**2))) if len(signal) else math.nan

    features["FileName"] = file_path.name
    features["PeakAmplitude"] = peak_amp
    features["RootMeanSquare"] = rms
    if rms and not math.isnan(rms):
        features["CrestFactor"] = peak_amp / rms
    else:
        features["CrestFactor"] = math.nan
    features["Skewness"] = _safe_stat(skew, signal)
    features["Kurtosis"] = _safe_stat(kurtosis, signal)

    peak_ok, peak_t = first_peak_passes_window(time, signal, peak_window)
    features["FirstPeakTime"] = peak_t if peak_t is not None else math.nan
    features["FirstPeakInWindow"] = peak_ok

    # Energy decay rate: time to drop below 10% of peak after the peak
    energy_decay = math.nan
    if len(signal) and peak_amp not in (0, math.nan):
        peak_idx = int(np.argmax(abs_signal))
        threshold = peak_amp * 0.1
        tail = abs_signal[peak_idx:]
        below = np.where(tail < threshold)[0]
        if below.size and peak_idx + below[0] < len(time):
            energy_decay = float(time[peak_idx + below[0]] - time[peak_idx])
    features["EchoAttenuation"] = energy_decay

    # Signal duration between first and last non-negligible sample
    duration = math.nan
    if len(signal) and len(time):
        mask = abs_signal > 1e-6
        if np.any(mask):
            idx = np.where(mask)[0]
            duration = float(time[idx[-1]] - time[idx[0]])
    features["SignalDuration"] = duration

    fs = compute_sampling_frequency(time)
    features["SamplingFrequency"] = fs

    # Frequency features
    dom_freq = math.nan
    bandwidth = math.nan
    spectral_centroid = math.nan
    if not math.isnan(fs) and len(signal) > 1:
        n = len(signal)
        yf = fft(signal)
        xf = fftfreq(n, 1 / fs)
        positive = xf[: n // 2]
        magnitude = np.abs(yf[: n // 2])
        if positive.size and np.sum(magnitude) > 0:
            dom_idx = int(np.argmax(magnitude))
            dom_freq = float(positive[dom_idx])
            peak_mag = np.max(magnitude)
            half_mag = peak_mag / 2.0
            above = np.where(magnitude >= half_mag)[0]
            if above.size:
                bandwidth = float(positive[above[-1]] - positive[above[0]])
            spectral_centroid = float(np.sum(positive * magnitude) / np.sum(magnitude))
    features["DominantFrequency"] = dom_freq
    features["Bandwidth"] = bandwidth
    features["SpectralCentroid"] = spectral_centroid

    conc = parse_concentration_from_name(file_path)
    features["Concentration"] = conc if conc is not None else math.nan
    return features
