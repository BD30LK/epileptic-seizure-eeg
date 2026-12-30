# Interpretable EEG Seizure Recognition Using Time, Frequency and Wavelet Features

**A reproducible signal-processing pipeline for the Epileptic Seizure Recognition benchmark**

Course design project — Biomedical Signal Processing (BMSP)

![Pipeline overview](figures/fig_pipeline.png)

## Research question

Can interpretable time-, frequency- and wavelet-domain features separate epileptic seizure EEG segments from non-seizure segments when **recording identity is respected**? The project also asks which feature families and classifiers contribute, how large a conventional random segment split's optimism is, and how well the pipeline extends to five-class EEG state recognition.

## Main deliverables

- [Course Design Report](reports/Course_Design_Report.pdf) (24 pages)
- [Code Documentation and README](reports/Code_Documentation.pdf) (6 pages)

The report is the full methodology, results, discussion and conclusion document. The code documentation is the typeset README and code guide required by the course.

## Key results

| Task | Selected by grouped CV | Held-out result | Best held-out result |
|---|---|---|---|
| Binary seizure vs non-seizure | Hist. gradient boosting, CV F1 0.943 ± 0.009 | F1 0.938, AUC 0.998, sensitivity 0.896, specificity 0.997 | SVM (RBF), F1 0.948 |
| Five-class EEG state | Hist. gradient boosting, CV macro-F1 0.749 ± 0.017 | macro-F1 0.717, accuracy 71.6%, recording-level accuracy 82.0% | Random forest, macro-F1 0.719 |

The central methodological result is the leakage audit:

| Split | Binary F1 | Five-class macro-F1 | Test segments from recordings seen in training |
|---|---:|---:|---:|
| Recording-grouped (primary) | 0.938 | 0.717 | 0.0% |
| Random segment (diagnostic only) | 0.977 | 0.801 | 100.0% |

The random split looks better because it places segments from the same recordings on both sides of the split. It is reported only to quantify that optimism; it is not the primary evaluation.

Other results: the combined feature set is stronger than any single family (grouped-CV F1 0.943); feature-family ablation and permutation importance show contributions from time, frequency and wavelet descriptors; the top permutation-importance features are `variance`, `wavelet_energy_d3`, `energy` and `zero_crossing_rate`. The additional 0.5–40 Hz filter is not necessary for this already band-limited benchmark; the unfiltered variant (DC removal only) performed slightly better (held-out F1 0.954 vs 0.938), and this is reported as a sensitivity analysis rather than silently changing the primary pipeline.

## Repository layout

```text
epileptic-seizure-eeg/
|-- data/
|   `-- raw/                 # gitignored: downloaded CSV and archive
|   `-- processed/           # gitignored: extracted feature tables
|-- figures/                 # report PNGs
|-- reports/                 # Course_Design_Report.pdf, Code_Documentation.pdf
|-- results/                 # CSV/JSON result tables
|-- scripts/
|   `-- continue_experiments.py   # recovery utility after a checkpoint
|-- src/
|   |-- config.py            # paths, seed, labels, feature groups
|   |-- download_data.py     # download and SHA-256 verification
|   |-- data.py              # loading, recording groups, audit
|   |-- preprocessing.py     # DC removal and Butterworth filter
|   |-- features.py          # 42 time/frequency/wavelet features
|   |-- modeling.py          # splits, classifiers, metrics, bootstrap
|   |-- experiments.py       # full experiment run
|   |-- figures.py           # report figures
|   |-- report_context.py    # loads results for the PDF builders
|   |-- pdf_kit.py           # shared ReportLab layout helpers
|   |-- build_course_report.py
|   |-- build_code_documentation.py
|   `-- build_reports.py     # build both PDFs
|-- tests/test_pipeline.py
|-- pytest.ini
|-- requirements.txt
|-- README.md
`-- LICENSE
```

## Quick start

Tested with Python 3.12.14 on Windows. A fresh virtual environment is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
python -m src.download_data
python -m src.experiments
python -m src.figures
python -m src.build_reports
```

`python -m src.download_data` retrieves the public Kaggle CSV, checks its SHA-256 hash, and extracts it to `data/raw/`. `python -m src.experiments` writes all result tables and takes on the order of 10–20 minutes on a single CPU core. `python -m src.figures` recreates all figures. `python -m src.build_reports` builds both PDFs.

The pipeline defaults to one worker process (`EEG_N_JOBS=1`) for deterministic, sandbox-friendly execution. On a normal workstation set `EEG_N_JOBS=-1` (or another value) to parallelise independent fits. No GPU is required.

## Data

The source is the Kaggle distribution of the Epileptic Seizure Recognition dataset:

- Kaggle: <https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition>
- UCI Machine Learning Repository, dataset ID 388: <https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition>
- Original Bonn study: R. G. Andrzejak et al., *Physical Review E* 64, 061907 (2001), doi:10.1103/PhysRevE.64.061907

The CSV has 11,500 rows × 178 signal columns, five labels, and an undocumented identifier column. The pipeline uses that column to reconstruct **500 recording groups of 23 segments each** (five groups lack the final token and are recovered from the preceding token). Every group has exactly 23 segments and one label; there are 100 groups per class. The raw CSV is not committed; the download script retrieves and verifies it.

Label mapping: 1 = seizure, 2 = tumor region, 3 = healthy area, 4 = eyes closed, 5 = eyes open. Classes 2–5 are non-seizure states. The binary task maps class 1 against classes 2–5.

## Method summary

1. **Preprocessing:** per-segment DC removal and a fourth-order zero-phase Butterworth band-pass at 0.5–40 Hz. No per-segment z-scoring is used; absolute amplitude is informative. Feature scaling, when required by a classifier, is fitted only on training folds.
2. **Features (42 per segment):** 15 time-domain descriptors (amplitude, shape, Hjorth mobility/complexity, zero-crossing rate, line length, etc.), 16 spectral descriptors (Welch PSD band powers and shape descriptors) and 11 wavelet descriptors (db4, four levels).
3. **Classifiers:** logistic regression, RBF support-vector machine, random forest and histogram gradient boosting, with balanced class weights and a compact grouped-CV hyperparameter search.
4. **Primary evaluation:** 400 training recordings / 100 held-out recordings; five recording-grouped CV folds; test partition used once. Metrics include accuracy, balanced accuracy, F1, macro-F1, ROC-AUC, average precision, sensitivity and specificity, plus majority-vote recording-level metrics and cluster-bootstrap confidence intervals.
5. **Secondary analyses:** feature-family ablation, permutation importance, preprocessing sensitivity and a random-split leakage audit. The five-class extension reuses the binary-selected hyperparameters and is explicitly exploratory.

## Reproducibility

- Random seed: 42.
- Raw CSV SHA-256: `5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b`.
- Python 3.12.14; NumPy 2.6.0; pandas 3.1.2; SciPy 1.18.1; scikit-learn 1.10.0; Matplotlib 3.11.2; PyWavelets 1.10.0; seaborn 0.13.2; ReportLab 5.2.0.
- The split and CV fold assignments are written to `results/splits.csv`. All main results use recording-grouped evaluation; no test data are used for model selection.
- `scripts/continue_experiments.py` can resume after a binary/multiclass checkpoint; the canonical entry point is `python -m src.experiments`.

## Tests

```bash
python -m pytest -q
```

Seven structural tests cover the dataset shape, the 500-group reconstruction, label consistency, feature finiteness, the grouped split, the expected random-split overlap and group leakage inside CV folds. The suite passes on the reported environment.

## Student details and repository

The cover pages read the course, student name, student ID and repository URL from `src/config.py`:

- Course: Biomedical Signal Processing
- Student: Luo Kun
- Student ID: 2315106022
- Repository: https://github.com/BD30LK/epileptic-seizure-eeg

If any of these details change, update the constants in `src/config.py` and rebuild:

```bash
python -m src.build_reports
```

The repository must be public and the final GitHub URL in the report must match the public repository.

## Limitations

This is a methodology-focused course project, not a clinical validation. The CSV has no subject identifiers, so recording-grouped validation cannot exclude subject-level leakage across different recordings. The five-class hyperparameters were selected on the binary task, not separately tuned. Only one outer split and one dataset are used. No threshold calibration, external validation or prospective evaluation was performed. The model is not a medical device and must not be used for diagnosis or patient care.

## Licence and citation

The code is released under the MIT License (see `LICENSE`). The raw dataset remains subject to the terms of its original distributors and is not redistributed here. Please cite Andrzejak et al. (2001), the UCI repository and the Kaggle distribution when using the data.
