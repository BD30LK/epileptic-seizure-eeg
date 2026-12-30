"""Signal preprocessing.

The distributed Kaggle/UCI segments were derived from recordings that had
already been band-pass filtered (0.53-40 Hz) and 12-bit digitised by the
original authors.  For a transparent pipeline we still apply a short, zero-
phase Butterworth band-pass (0.5-40 Hz) and remove each segment's DC offset.
We deliberately do NOT z-score each segment: absolute amplitude and power are
clinically relevant and the classifier should be allowed to use them.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import (
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    FILTER_ORDER,
    FS,
    N_SAMPLES,
)


@lru_cache(maxsize=8)
def bandpass_sos(
    fs: float = FS,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Return second-order sections for a zero-phase Butterworth band-pass."""
    nyquist = fs / 2.0
    if not (0.0 < low_hz < high_hz < nyquist):
        raise ValueError(
            f"Invalid band-pass edges ({low_hz}, {high_hz}) for fs={fs}."
        )
    return butter(
        order,
        [low_hz / nyquist, high_hz / nyquist],
        btype="bandpass",
        output="sos",
    )


def preprocess_segment(
    segment: np.ndarray,
    use_bandpass: bool = True,
    fs: float = FS,
) -> np.ndarray:
    """Remove DC and optionally band-pass filter one EEG segment."""
    if segment.shape != (N_SAMPLES,):
        raise ValueError(
            f"Expected a segment of length {N_SAMPLES}, got shape {segment.shape}."
        )
    values = np.asarray(segment, dtype=np.float64)
    values = values - values.mean()
    if use_bandpass:
        values = sosfiltfilt(bandpass_sos(fs=fs), values)
    if not np.isfinite(values).all():
        raise ValueError("Preprocessing produced non-finite values.")
    return values


def preprocess_signals(
    signals: np.ndarray,
    use_bandpass: bool = True,
    fs: float = FS,
) -> np.ndarray:
    """Apply :func:`preprocess_segment` to a (n_segments, n_samples) array."""
    if signals.ndim != 2 or signals.shape[1] != N_SAMPLES:
        raise ValueError(
            f"Expected shape (n, {N_SAMPLES}), got {signals.shape}."
        )
    processed = np.empty_like(signals, dtype=np.float64)
    for row, segment in enumerate(signals):
        processed[row] = preprocess_segment(segment, use_bandpass=use_bandpass, fs=fs)
    return processed
