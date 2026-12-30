"""Central configuration for the EEG seizure-recognition project.

All paths are resolved relative to the repository root so that the pipeline can
be launched from any working directory with ``python -m src...``.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

# Reproducibility
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
# One process is the safe default in sandboxed Windows sessions, where joblib's
# process-based pools are blocked.  Set EEG_N_JOBS=-1 on a normal workstation
# to parallelise independent fits.
N_JOBS = int(os.environ.get("EEG_N_JOBS", "1"))

# Signal properties (Bonn / UCI / Kaggle EEG dataset)
FS = 173.61
N_SAMPLES = 178
SEGMENT_DURATION_S = N_SAMPLES / FS
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
FILTER_ORDER = 4
WAVELET_NAME = "db4"
WAVELET_LEVEL = 4

# Dataset identifiers
DATA_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "harunshimanto/epileptic-seizure-recognition"
)
KAGGLE_PAGE = "https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition"
ZIP_FILENAME = "epileptic-seizure-recognition.zip"
CSV_FILENAME = "Epileptic Seizure Recognition.csv"
EXPECTED_ZIP_SHA256 = "be694ceeae69166ae07aadd38ca0af593d6c513adbcf7633ff3241f958f661ab"
EXPECTED_CSV_SHA256 = "5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b"

# Label code -> readable name (mapping follows the course slide)
LABEL_NAMES = {
    1: "Seizure",
    2: "Tumor region",
    3: "Healthy area",
    4: "Eyes closed",
    5: "Eyes open",
}
SEIZURE_LABEL = 1
BINARY_NAMES = {0: "Non-seizure", 1: "Seizure"}

# EEG frequency bands in Hz
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}

# Feature lists (kept in this order everywhere)
TIME_FEATURES = [
    "dc_offset",
    "variance",
    "min",
    "max",
    "peak_to_peak",
    "median",
    "iqr",
    "energy",
    "skewness",
    "kurtosis",
    "zero_crossing_rate",
    "line_length",
    "hjorth_mobility",
    "hjorth_complexity",
    "crest_factor",
]

FREQ_FEATURES = [
    "log_bandpower_delta",
    "log_bandpower_theta",
    "log_bandpower_alpha",
    "log_bandpower_beta",
    "log_bandpower_gamma",
    "rel_bandpower_delta",
    "rel_bandpower_theta",
    "rel_bandpower_alpha",
    "rel_bandpower_beta",
    "rel_bandpower_gamma",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_entropy",
    "spectral_edge_95",
    "spectral_flatness",
    "dominant_frequency",
]

WAVELET_FEATURES = [
    "wavelet_energy_d1",
    "wavelet_energy_d2",
    "wavelet_energy_d3",
    "wavelet_energy_d4",
    "wavelet_energy_a4",
    "wavelet_rel_d1",
    "wavelet_rel_d2",
    "wavelet_rel_d3",
    "wavelet_rel_d4",
    "wavelet_rel_a4",
    "wavelet_entropy",
]

ALL_FEATURES = TIME_FEATURES + FREQ_FEATURES + WAVELET_FEATURES

FEATURE_GROUPS = {
    "time": TIME_FEATURES,
    "frequency": FREQ_FEATURES,
    "wavelet": WAVELET_FEATURES,
    "combined": ALL_FEATURES,
}

# Presentation / report settings
PROJECT_TITLE = (
    "Interpretable EEG Seizure Recognition Using Time, Frequency and Wavelet "
    "Features: A Reproducible Signal-Processing Pipeline"
)
REPOSITORY_URL = "https://github.com/BD30LK/epileptic-seizure-eeg"
COURSE_NAME = "Biomedical Signal Processing"
STUDENT_NAME = "Luo Kun"
STUDENT_ID = "2315106022"
REPORT_DATE = "31 December 2026"


def ensure_directories() -> None:
    """Create all output directories used by the pipeline."""
    for path in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES, REPORTS):
        path.mkdir(parents=True, exist_ok=True)
