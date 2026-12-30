"""Loading, validation and exploratory auditing of the EEG seizure dataset.

The Kaggle/UCI distribution has an undocumented first column with identifiers
such as ``X21.V1.791``.  The identifiers reveal that the 11,500 one-second
segments are 23 non-overlapping sub-segments of 500 longer recordings.  We
reconstruct a *recording group* from the last token (or, for five malformed
identifiers that lack this token, from the preceding token).  This grouping is
used to create leakage-free, recording-level train/test splits.

The grouping interpretation is validated empirically: every reconstructed
group contains exactly 23 segments, every group maps to a single label, and
there are exactly 100 groups per class.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    BANDS,
    CSV_FILENAME,
    DATA_RAW,
    EXPECTED_CSV_SHA256,
    FS,
    LABEL_NAMES,
    N_SAMPLES,
    SEGMENT_DURATION_S,
    SEIZURE_LABEL,
)


@dataclass(frozen=True)
class EEGDataset:
    """Signals and metadata for the 11,500 EEG segments."""

    signals: np.ndarray
    meta: pd.DataFrame


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reconstruct_recording_groups(segment_ids: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (recording_group, segment_index) for each row.

    Expected identifier forms:
        X21.V1.791  -> group R791, segment X21
        X8.V14      -> group MISS_V14, segment X8  (5 groups in this release)
    """
    parts = segment_ids.astype(str).str.split(".", n=2, expand=True)
    n_tokens = parts.notna().sum(axis=1)
    if not n_tokens.isin([2, 3]).all():
        raise ValueError(
            "Unexpected identifier format in the first column; expected 2 or 3 "
            "dot-separated tokens."
        )
    first = parts[0].astype("string")
    second = parts[1].astype("string")
    third = parts[2] if parts.shape[1] > 2 else pd.Series(pd.NA, index=parts.index)
    third = third.astype("string")

    group = third.map(lambda value: f"R{value}" if pd.notna(value) else None)
    group = group.where(group.notna(), "MISS_" + second)
    if group.isna().any():
        raise ValueError("Could not reconstruct a recording group for some rows.")
    return group.astype("string"), first.astype("string")


def load_dataset(csv_path: Path | None = None, verify_hash: bool = True) -> EEGDataset:
    """Load the CSV, reconstruct recording groups, and validate the data."""
    path = Path(csv_path) if csv_path is not None else DATA_RAW / CSV_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at {path}. Run `python -m src.download_data` "
            "or download the CSV from the Kaggle/UCI links in the README."
        )

    if verify_hash:
        observed = sha256_file(path)
        if observed != EXPECTED_CSV_SHA256:
            raise ValueError(
                f"CSV SHA256 mismatch. Expected {EXPECTED_CSV_SHA256}, got {observed}. "
                "The file may be incomplete or a different release. Set "
                "verify_hash=False to bypass this check."
            )

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The dataset CSV is empty.")

    id_column = frame.columns[0]
    label_column = "y"
    signal_columns = [f"X{i}" for i in range(1, N_SAMPLES + 1)]
    missing_columns = [column for column in signal_columns if column not in frame.columns]
    if label_column not in frame.columns or missing_columns:
        raise ValueError(
            "Unexpected CSV schema. Expected 178 signal columns X1..X178 and a "
            f"'y' label column. Missing: {missing_columns[:5]} ..."
        )

    segment_ids = frame[id_column].astype(str)
    labels = frame[label_column].to_numpy(dtype=np.int64)
    signals = frame[signal_columns].to_numpy(dtype=np.float64)

    groups, segment_index = reconstruct_recording_groups(segment_ids)

    if not np.isfinite(signals).all():
        raise ValueError("Signals contain missing or non-finite values.")
    if signals.shape[1] != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} samples per segment, got {signals.shape[1]}.")

    unknown = sorted(set(np.unique(labels)) - set(LABEL_NAMES))
    if unknown:
        raise ValueError(f"Unknown class labels: {unknown}")
    if not np.allclose(np.unique(labels), np.arange(1, 6)):
        raise ValueError("The dataset is expected to contain all five labels 1..5.")

    meta = pd.DataFrame(
        {
            "segment_id": segment_ids,
            "recording_group": groups,
            "segment_index": segment_index,
            "label": labels,
            "label_name": [LABEL_NAMES[int(label)] for label in labels],
            "seizure": (labels == SEIZURE_LABEL).astype(np.int64),
        }
    )

    validate_recording_structure(meta)
    return EEGDataset(signals=signals, meta=meta)


def validate_recording_structure(meta: pd.DataFrame) -> None:
    """Assert the reconstructed 23-segment/500-recordings structure."""
    if meta["segment_id"].duplicated().any():
        raise ValueError("Segment identifiers are not unique.")
    group_sizes = meta.groupby("recording_group").size()
    if set(group_sizes.unique()) != {23}:
        raise ValueError(
            "Reconstructed groups do not all contain exactly 23 segments: "
            f"{group_sizes.value_counts().to_dict()}"
        )
    if meta.groupby("recording_group")["label"].nunique().max() != 1:
        raise ValueError("A reconstructed recording group contains multiple labels.")
    group_labels = meta.groupby("recording_group")["label"].first()
    if len(group_labels) != 500:
        raise ValueError(f"Expected 500 recording groups, found {len(group_labels)}.")
    if group_labels.value_counts().sort_index().to_dict() != {
        1: 100,
        2: 100,
        3: 100,
        4: 100,
        5: 100,
    }:
        raise ValueError("Expected 100 recording groups per class.")


def summarize_dataset(dataset: EEGDataset, csv_hash: str | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable data audit used in results and the report."""
    signals = dataset.signals
    meta = dataset.meta
    _, counts = np.unique(signals, axis=0, return_counts=True)
    group_sizes = meta.groupby("recording_group").size()
    group_labels = meta.groupby("recording_group")["label"].first()
    special = sorted(
        group for group in meta["recording_group"].unique() if str(group).startswith("MISS_")
    )
    per_class = pd.DataFrame(
        {"label": [int(label) for label in np.unique(meta["label"])]}
    ).set_index("label")
    for label in per_class.index:
        subset = signals[meta["label"].to_numpy() == label]
        per_class.loc[label, "segments"] = subset.shape[0]
        per_class.loc[label, "recordings"] = meta.loc[meta["label"] == label, "recording_group"].nunique()
        per_class.loc[label, "mean_amplitude_std"] = float(subset.std(axis=1).mean())
        per_class.loc[label, "mean_abs_amplitude"] = float(np.abs(subset).mean())

    summary = {
        "n_segments": int(signals.shape[0]),
        "n_samples_per_segment": int(signals.shape[1]),
        "n_recordings": int(meta["recording_group"].nunique()),
        "n_subjects_available": 0,
        "sampling_rate_hz": FS,
        "segment_duration_s": float(SEGMENT_DURATION_S),
        "n_classes": 5,
        "class_counts": {str(int(k)): int(v) for k, v in meta["label"].value_counts().sort_index().items()},
        "class_names": {str(k): v for k, v in LABEL_NAMES.items()},
        "recordings_per_class": {
            str(int(k)): int(v) for k, v in group_labels.value_counts().sort_index().items()
        },
        "segments_per_recording_min": int(group_sizes.min()),
        "segments_per_recording_max": int(group_sizes.max()),
        "missing_values": int(pd.isna(meta).sum().sum()),
        "nonfinite_signal_values": int((~np.isfinite(signals)).sum()),
        "duplicate_waveforms": int((counts > 1).sum()),
        "flatline_segments": int((signals.std(axis=1) == 0).sum()),
        "special_groups_without_final_token": special,
        "special_group_labels": {
            group: int(meta.loc[meta["recording_group"] == group, "label"].iloc[0])
            for group in special
        },
        "bands_hz": {name: list(bounds) for name, bounds in BANDS.items()},
        "csv_sha256": csv_hash,
        "recording_group_definition": (
            "Last dot-separated token (R<token>); five groups with no final token "
            "are recovered from the preceding token (MISS_<token>). Validation: "
            "every group has 23 segments, one label and 100 groups exist per class."
        ),
        "per_class": {
            str(int(label)): {
                key: (int(value) if key in {"segments", "recordings"} else float(value))
                for key, value in row.items()
            }
            for label, row in per_class.iterrows()
        },
    }
    return summary


def save_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
