"""Signal loading and deterministic ECG/PPG feature extraction."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import kurtosis, skew


def load_signal(path: str | Path, fs: float, channel: str | None = None,
                kind: str = "ecg") -> np.ndarray:
    """Load one numeric CSV column or one channel from a WFDB record."""
    path = Path(path)
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[1] / path).resolve()
    if path.suffix.lower() == ".hea":
        path = path.with_suffix("")
    if path.suffix.lower() in {".csv", ".txt"}:
        # Keep pandas optional for API-only signal processing; CSV loading still uses it.
        import pandas as pd

        frame = pd.read_csv(path)
        if channel and channel in frame.columns:
            values = pd.to_numeric(frame[channel], errors="coerce").to_numpy()
        else:
            numeric = frame.select_dtypes(include=[np.number])
            if numeric.empty:
                raise ValueError(f"No numeric signal column found in {path}")
            values = numeric.iloc[:, 0].to_numpy()
    else:
        try:
            import wfdb
        except ImportError as exc:
            raise RuntimeError("Install wfdb to read WFDB records: pip install wfdb") from exc
        record = wfdb.rdrecord(str(path))
        names = [str(name) for name in record.sig_name]
        if channel and channel in names:
            index = names.index(channel)
        else:
            index = 0
            if len(names) > 1:
                # Prefer a channel whose header name matches the signal requested.
                wanted = "ppg|pleth" if kind.lower() == "ppg" else "ecg|(^ii$)"
                found = next((i for i, name in enumerate(names) if re.search(wanted, name, re.I)), None)
                if found is not None:
                    index = found
        values = record.p_signal[:, index]
        if record.fs and not np.isclose(float(record.fs), float(fs)):
            raise ValueError(f"Manifest fs={fs} does not match WFDB header fs={record.fs} for {path}")
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < max(16, int(fs * 5)):
        raise ValueError(f"Signal is too short (need at least 5 seconds): {path}")
    return values


def _safe_filter(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    nyquist = fs / 2.0
    lo = max(0.01, low / nyquist)
    hi = min(0.99, high / nyquist)
    if lo >= hi or x.size < 24:
        return x - np.median(x)
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    try:
        return sosfiltfilt(sos, x)
    except ValueError:
        return x - np.median(x)


def _features(prefix: str, x: np.ndarray, fs: float, low: float, high: float) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 16:
        raise ValueError(f"{prefix} signal must contain at least 16 finite samples")
    y = _safe_filter(x, fs, low, high)
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med))) + 1e-12
    z = np.clip((y - med) / mad, -20, 20)
    duration = len(y) / fs
    result = {
        f"{prefix}_duration_s": duration,
        f"{prefix}_mean": float(np.mean(y)),
        f"{prefix}_std": float(np.std(y)),
        f"{prefix}_mad": mad,
        f"{prefix}_range": float(np.percentile(y, 95) - np.percentile(y, 5)),
        f"{prefix}_skew": float(np.nan_to_num(skew(y), nan=0.0)),
        f"{prefix}_kurtosis": float(np.nan_to_num(kurtosis(y), nan=0.0)),
        f"{prefix}_line_length": float(np.mean(np.abs(np.diff(z)))) if len(z) > 1 else 0.0,
    }
    # Spectral power fractions; frequency bounds adapt to the sample rate.
    freqs, power = welch(y, fs=fs, nperseg=min(len(y), max(16, int(fs * 4))))
    total = float(np.sum(power)) + 1e-12
    bands = [(0.5, 4), (4, 8), (8, 15), (15, 30), (30, 45)]
    for left, right in bands:
        mask = (freqs >= left) & (freqs < min(right, fs / 2))
        result[f"{prefix}_power_{left}_{right}"] = float(np.sum(power[mask]) / total)

    # Peak intervals capture rhythm regularity. Thresholding is performed on
    # robustly normalized signals so ECG and optical sensor units can differ.
    min_distance = max(1, int(fs * 0.30))
    peaks, _ = find_peaks(z, distance=min_distance, prominence=0.8)
    intervals = np.diff(peaks) / fs if len(peaks) >= 2 else np.array([], dtype=float)
    if intervals.size:
        hr = 60.0 / np.maximum(intervals, 1e-6)
        result.update({
            f"{prefix}_peak_count_per_min": float(len(peaks) / duration * 60),
            f"{prefix}_rate_median_bpm": float(np.median(hr)),
            f"{prefix}_interval_std_s": float(np.std(intervals)),
            f"{prefix}_interval_rmssd_s": float(np.sqrt(np.mean(np.diff(intervals) ** 2))) if len(intervals) > 1 else 0.0,
            f"{prefix}_interval_cv": float(np.std(intervals) / (np.mean(intervals) + 1e-12)),
            f"{prefix}_interval_pnn50": float(np.mean(np.abs(np.diff(intervals)) > 0.05)) if len(intervals) > 1 else 0.0,
            f"{prefix}_has_intervals": 1.0,
        })
    else:
        result.update({
            f"{prefix}_peak_count_per_min": 0.0,
            f"{prefix}_rate_median_bpm": 0.0,
            f"{prefix}_interval_std_s": 0.0,
            f"{prefix}_interval_rmssd_s": 0.0,
            f"{prefix}_interval_cv": 0.0,
            f"{prefix}_interval_pnn50": 0.0,
            f"{prefix}_has_intervals": 0.0,
        })
    return result


def extract_pair_features(ecg: np.ndarray, ppg: np.ndarray, fs: float) -> dict[str, float]:
    """Extract fixed ECG, PPG, and agreement features from a paired segment."""
    if not np.isfinite(fs) or fs < 20 or fs > 2000:
        raise ValueError("Sampling rate must be between 20 and 2000 Hz")
    ecg_features = _features("ecg", ecg, fs, 0.5, min(40.0, fs * 0.45))
    ppg_features = _features("ppg", ppg, fs, 0.5, min(8.0, fs * 0.45))
    e_rate = ecg_features["ecg_rate_median_bpm"]
    p_rate = ppg_features["ppg_rate_median_bpm"]
    return {
        **ecg_features,
        **ppg_features,
        "ecg_ppg_rate_difference_bpm": abs(e_rate - p_rate),
        "ecg_ppg_rate_ratio": e_rate / (p_rate + 1e-6),
        "ecg_ppg_interval_cv_difference": abs(ecg_features["ecg_interval_cv"] - ppg_features["ppg_interval_cv"]),
    }
