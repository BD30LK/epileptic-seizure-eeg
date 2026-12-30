"""Feature extraction from one-second EEG segments.

Three complementary, interpretable feature families are implemented:

1. Time domain: amplitude statistics, Hjorth parameters, zero-crossing rate,
   line length and crest factor.
2. Frequency domain: log powers and relative powers in five EEG bands,
   spectral centroid/bandwidth/entropy, 95% spectral edge, flatness and the
   dominant frequency (Welch PSD).
3. Wavelet domain: db4 discrete wavelet energies and their relative shares,
   plus normalised wavelet entropy.

All features are computed independently per segment, so feature extraction
cannot leak label information.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from .config import (
    ALL_FEATURES,
    BANDS,
    FREQ_FEATURES,
    FS,
    N_SAMPLES,
    TIME_FEATURES,
    WAVELET_FEATURES,
    WAVELET_LEVEL,
    WAVELET_NAME,
)
from .preprocessing import preprocess_segment

EPS = 1e-12


def _safe_log10(value: float) -> float:
    return float(np.log10(max(value, 0.0) + EPS))


def _band_powers(psd: np.ndarray, freqs: np.ndarray) -> tuple[list[float], list[float]]:
    if freqs.size < 2:
        raise ValueError("PSD has too few frequency bins.")
    step = float(freqs[1] - freqs[0])
    powers: list[float] = []
    for low, high in BANDS.values():
        mask = (freqs >= low) & (freqs < high)
        powers.append(float(np.sum(psd[mask]) * step))
    total = float(sum(powers))
    if total <= 0:
        relative = [0.0 for _ in powers]
    else:
        relative = [power / total for power in powers]
    return powers, relative


def _spectral_features(segment: np.ndarray, fs: float) -> list[float]:
    # A 128-point Hann window with 50% overlap is long enough for stable band
    # estimates while remaining appropriate for 178-sample segments.
    freqs, psd = welch(
        segment,
        fs=fs,
        window="hann",
        nperseg=128,
        noverlap=64,
        nfft=256,
        detrend=False,
        scaling="density",
    )
    mask = (freqs >= 0.5) & (freqs <= 40.0)
    freqs = freqs[mask]
    psd = psd[mask]
    if freqs.size == 0:
        raise ValueError("No Welch bins fall inside the analysis band.")

    powers, relative = _band_powers(psd, freqs)
    total_power = float(np.sum(psd))
    if total_power <= 0:
        centroid = 0.0
        bandwidth = 0.0
        entropy = 0.0
        flatness = 0.0
        dominant = 0.0
        edge_95 = 0.0
    else:
        centroid = float(np.sum(freqs * psd) / total_power)
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / total_power))
        distribution = psd / total_power
        nonzero = distribution > 0
        entropy = float(
            -np.sum(distribution[nonzero] * np.log(distribution[nonzero]))
            / np.log(distribution.size)
        )
        flatness = float(np.exp(np.mean(np.log(psd + EPS))) / np.mean(psd + EPS))
        dominant = float(freqs[int(np.argmax(psd))])
        cumulative = np.cumsum(psd)
        threshold = 0.95 * cumulative[-1]
        edge_95 = float(freqs[int(np.searchsorted(cumulative, threshold))])

    log_powers = [_safe_log10(power) for power in powers]
    return log_powers + relative + [
        centroid,
        bandwidth,
        entropy,
        edge_95,
        flatness,
        dominant,
    ]


def _hjorth(segment: np.ndarray) -> tuple[float, float]:
    variance = float(np.var(segment))
    if variance <= 0:
        return 0.0, 0.0
    first = np.diff(segment)
    first_variance = float(np.var(first))
    mobility = float(np.sqrt(first_variance / variance))
    if first_variance <= 0 or mobility <= 0:
        return mobility, 0.0
    second_variance = float(np.var(np.diff(first)))
    mobility_first = float(np.sqrt(second_variance / first_variance))
    return mobility, float(mobility_first / mobility)


def _wavelet_features(segment: np.ndarray) -> list[float]:
    coefficients = pywt.wavedec(
        segment,
        WAVELET_NAME,
        mode="symmetric",
        level=WAVELET_LEVEL,
    )
    approximation = coefficients[0]
    details = coefficients[1:]  # D4, D3, D2, D1 for level=4
    energy: dict[str, float] = {"A4": float(np.sum(np.square(approximation)))}
    for level, detail in zip(range(WAVELET_LEVEL, 0, -1), details):
        energy[f"D{level}"] = float(np.sum(np.square(detail)))
    ordered = [energy[f"D{level}"] for level in range(1, WAVELET_LEVEL + 1)]
    ordered.append(energy["A4"])
    total = float(sum(ordered))
    if total <= 0:
        relative = [0.0 for _ in ordered]
        entropy = 0.0
    else:
        relative = [value / total for value in ordered]
        distribution = np.asarray(relative)
        nonzero = distribution > 0
        entropy = float(
            -np.sum(distribution[nonzero] * np.log(distribution[nonzero]))
            / np.log(len(ordered))
        )
    return ordered + relative + [entropy]


def _time_features(segment: np.ndarray, raw_segment: np.ndarray) -> list[float]:
    variance = float(np.var(segment))
    minimum = float(np.min(segment))
    maximum = float(np.max(segment))
    median = float(np.median(segment))
    q25, q75 = np.percentile(segment, [25, 75])
    energy = float(np.sum(np.square(segment)))
    skewness = float(scipy_skew(segment, bias=False))
    excess_kurtosis = float(scipy_kurtosis(segment, fisher=True, bias=False))
    tolerance = 1e-12
    zero_crossings = int(np.sum(segment[:-1] * segment[1:] < 0))
    zero_crossing_rate = zero_crossings / float(segment.size - 1)
    line_length = float(np.mean(np.abs(np.diff(segment))))
    mobility, complexity = _hjorth(segment)
    rms = float(np.sqrt(np.mean(np.square(segment))))
    crest_factor = float((np.max(np.abs(segment)) / rms)) if rms > tolerance else 0.0
    return [
        float(np.mean(raw_segment)),
        variance,
        minimum,
        maximum,
        maximum - minimum,
        median,
        float(q75 - q25),
        energy,
        skewness,
        excess_kurtosis,
        float(zero_crossing_rate),
        line_length,
        mobility,
        complexity,
        crest_factor,
    ]


def features_for_segment(
    raw_segment: np.ndarray,
    processed_segment: np.ndarray,
    fs: float = FS,
) -> list[float]:
    """Extract all 42 features for one segment in the canonical order."""
    return (
        _time_features(processed_segment, raw_segment)
        + _spectral_features(processed_segment, fs=fs)
        + _wavelet_features(processed_segment)
    )


def extract_features(
    signals: np.ndarray,
    use_bandpass: bool = True,
    fs: float = FS,
    return_processed: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Extract features for all rows of a (n_segments, 178) array.

    Returns a DataFrame with columns ``ALL_FEATURES``.  The DataFrame order is
    identical to the input row order, which is also the order of the metadata
    returned by :func:`src.data.load_dataset`.
    """
    if signals.ndim != 2 or signals.shape[1] != N_SAMPLES:
        raise ValueError(f"Expected shape (n, {N_SAMPLES}), got {signals.shape}.")
    rows: list[list[float]] = []
    processed = np.empty_like(signals, dtype=np.float64)
    for index, raw_segment in enumerate(signals):
        processed_segment = preprocess_segment(
            raw_segment, use_bandpass=use_bandpass, fs=fs
        )
        processed[index] = processed_segment
        rows.append(features_for_segment(raw_segment, processed_segment, fs=fs))

    table = pd.DataFrame(rows, columns=ALL_FEATURES)
    if table.shape[1] != len(ALL_FEATURES):
        raise AssertionError("Feature column mismatch.")
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Feature extraction produced NaN or infinite values.")
    if return_processed:
        return table, processed
    return table


def feature_group_columns(group: str) -> list[str]:
    """Return the ordered feature columns for a named feature group."""
    mapping = {
        "time": TIME_FEATURES,
        "frequency": FREQ_FEATURES,
        "wavelet": WAVELET_FEATURES,
        "combined": ALL_FEATURES,
    }
    if group not in mapping:
        raise KeyError(f"Unknown feature group {group!r}; choose from {sorted(mapping)}.")
    return list(mapping[group])


def summary_by_class(features: pd.DataFrame, labels: Iterable[int]) -> pd.DataFrame:
    """Compute mean and standard deviation of each feature per class."""
    target = np.asarray(list(labels))
    if len(target) != len(features):
        raise ValueError("features and labels have different lengths.")
    frame = features.copy()
    frame["label"] = target
    grouped = frame.groupby("label")
    means = grouped[ALL_FEATURES].mean().add_prefix("mean_")
    stds = grouped[ALL_FEATURES].std().add_prefix("std_")
    return pd.concat([means, stds], axis=1).reset_index()
