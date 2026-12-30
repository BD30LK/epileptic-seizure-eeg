"""Build ``reports/Code_Documentation.pdf`` (README and code guide)."""

from __future__ import annotations

import textwrap

from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics

from .config import (
    COURSE_NAME,
    PROJECT_TITLE,
    REPORT_DATE,
    REPORTS,
    REPOSITORY_URL,
    STUDENT_ID,
    STUDENT_NAME,
)
from .pdf_kit import (
    CONTENT_WIDTH,
    DARK,
    FONT_HEADING,
    GOLD,
    MARGIN_LEFT,
    MARGIN_RIGHT,
    MUTED,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    TEAL,
    TEAL_LIGHT,
    TEAL_MID,
    WHITE,
    ContentBuilder,
    PdfReport,
    make_styles,
    validate_pdf,
)
from .report_context import f3, load_context, package_versions, pct


def draw_code_cover(canvas, doc) -> None:  # noqa: ANN001
    canvas.saveState()
    band_height = 12.8 * cm
    band_bottom = PAGE_HEIGHT - band_height
    canvas.setFillColor(TEAL)
    canvas.rect(0, band_bottom, PAGE_WIDTH, band_height, fill=1, stroke=0)
    canvas.setFillColor(GOLD)
    canvas.rect(0, band_bottom - 0.11 * cm, PAGE_WIDTH, 0.11 * cm, fill=1, stroke=0)

    canvas.setFillColor(WHITE)
    canvas.setFont(FONT_HEADING, 8.5)
    canvas.drawString(MARGIN_LEFT, PAGE_HEIGHT - 1.7 * cm, "BMSP  /  CODE DOCUMENTATION AND README")
    canvas.setFont(FONT_HEADING, 9)
    canvas.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, PAGE_HEIGHT - 1.7 * cm, "2026")

    canvas.setFont("HeadingBold", 25)
    canvas.drawString(MARGIN_LEFT, PAGE_HEIGHT - 4.2 * cm, "Code Documentation")
    canvas.drawString(MARGIN_LEFT, PAGE_HEIGHT - 5.25 * cm, "and README")

    y = PAGE_HEIGHT - 6.55 * cm
    canvas.setFont(FONT_HEADING, 11)
    for line in textwrap.wrap(
        "A reproducible pipeline for the Epileptic Seizure Recognition benchmark",
        width=58,
    ):
        canvas.drawString(MARGIN_LEFT, y, line)
        y -= 0.6 * cm

    y = band_bottom - 1.4 * cm
    rows = [
        ("COURSE", COURSE_NAME),
        ("STUDENT", STUDENT_NAME),
        ("STUDENT ID", STUDENT_ID),
        ("VERSION / DATE", f"1.0 / {REPORT_DATE}"),
    ]
    for label, value in rows:
        canvas.setFillColor(MUTED)
        canvas.setFont(FONT_HEADING, 7.2)
        canvas.drawString(MARGIN_LEFT, y, label)
        canvas.setFillColor(DARK)
        canvas.setFont("Body", 10.2)
        canvas.drawString(MARGIN_LEFT, y - 0.63 * cm, value)
        y -= 1.3 * cm

    box_top = band_bottom - 6.7 * cm
    box_bottom = box_top - 1.15 * cm
    canvas.setFillColor(TEAL_LIGHT)
    canvas.setStrokeColor(TEAL_MID)
    canvas.setLineWidth(0.6)
    canvas.roundRect(MARGIN_LEFT, box_bottom, CONTENT_WIDTH, box_top - box_bottom, 4, fill=1, stroke=1)
    canvas.setFillColor(MUTED)
    canvas.setFont(FONT_HEADING, 7.0)
    canvas.drawString(MARGIN_LEFT + 0.35 * cm, box_top - 0.35 * cm, "PUBLIC REPOSITORY")
    canvas.setFillColor(TEAL)
    url_size = 8.2
    while pdfmetrics.stringWidth(REPOSITORY_URL, "Heading", url_size) > CONTENT_WIDTH - 0.75 * cm and url_size > 6:
        url_size -= 0.3
    canvas.setFont("Heading", url_size)
    canvas.drawString(MARGIN_LEFT + 0.35 * cm, box_bottom + 0.32 * cm, REPOSITORY_URL)

    canvas.setFillColor(MUTED)
    canvas.setFont(FONT_HEADING, 6.9)
    canvas.drawString(
        MARGIN_LEFT,
        1.85 * cm,
        "This document is the README and code guide for the accompanying course design report.",
    )
    canvas.restoreState()


def build() -> None:
    ctx = load_context()
    styles = make_styles()
    b = ContentBuilder(styles)
    b.default_body_style = "body_left"

    b.h1("1. Overview")
    b.p(
        "This repository contains a complete, reproducible signal-processing pipeline for the Epileptic "
        "Seizure Recognition benchmark derived from the Bonn EEG database. The pipeline reconstructs 500 "
        "recording groups of 23 segments each, applies a 0.5–40 Hz preprocessing stage, extracts 42 "
        "time-, frequency- and wavelet-domain features, and trains four classifiers. The main evaluation "
        "uses a recording-level 80/20 split and five-fold recording-grouped cross-validation. A random "
        "segment split is reported only as a leakage audit."
    )
    b.p(
        "The primary research question is whether interpretable hand-crafted EEG features can separate "
        "seizure from non-seizure segments when recording identity is respected, and how feature family "
        "and classifier choice affect the result. The project also quantifies the optimism of a conventional "
        "segment-level random split and explores a five-class extension."
    )
    b.h2("1.1 Headline results")
    sel_b = ctx.binary_selected_row
    best_b = ctx.binary_best_test_row
    sel_m = ctx.multiclass_selected_row
    best_m = ctx.multiclass_best_test_row
    b.p(
        f"On 100 held-out recordings (2,300 segments), the CV-selected {sel_b['model_display']} reached "
        f"seizure F1 {f3(sel_b['test_f1_positive'])} and AUC {f3(sel_b['test_roc_auc'])}. Across the four "
        f"binary classifiers, F1 ranged from {f3(ctx.binary['test_f1_positive'].min())} to "
        f"{f3(ctx.binary['test_f1_positive'].max())}. The best held-out F1 was {f3(best_b['test_f1_positive'])} "
        f"from the {best_b['model_display']}. The five-class task reached a best held-out macro-F1 of "
        f"{f3(best_m['test_f1_macro'])}; the CV-selected {sel_m['model_display']} reached "
        f"{f3(sel_m['test_f1_macro'])}. The recording-grouped split is the primary evaluation; the random-split "
        "audit is not."
    )
    b.callout(
        "Selected results (held-out test recordings)",
        f"Binary F1 up to {f3(best_b['test_f1_positive'])}; CV-selected {sel_b['model_display']} "
        f"F1 {f3(sel_b['test_f1_positive'])}. "
        f"Five-class macro-F1 up to {f3(best_m['test_f1_macro'])}. "
        f"Recording-level accuracy for the CV-selected binary model: {pct(sel_b['recording_accuracy'])}.",
    )

    b.h1("2. Quick start")
    b.p(
        "The commands below assume Python 3.12 and a fresh virtual environment. On Windows, activate it "
        "with <font face=\"Mono\">.venv\\Scripts\\activate</font>; on macOS or Linux use "
        "<font face=\"Mono\">source .venv/bin/activate</font>. All commands are run from the repository root."
    )
    b.code(
        "python -m venv .venv\n"
        "pip install -r requirements.txt\n"
        "python -m src.download_data\n"
        "python -m src.experiments\n"
        "python -m src.figures\n"
        "python -m src.build_reports"
    )
    b.p(
        "The download script retrieves the public Kaggle CSV, verifies its SHA-256 hash, and extracts it "
        "into <font face=\"Mono\">data/raw/</font>. The experiment command writes all numerical results to "
        "<font face=\"Mono\">results/</font>. The figure command recreates every PNG. The final command "
        "builds both PDF deliverables: <font face=\"Mono\">reports/Course_Design_Report.pdf</font> and "
        "<font face=\"Mono\">reports/Code_Documentation.pdf</font>."
    )
    b.p(
        "The full experiment is CPU-intensive and can take on the order of 10–20 minutes on one CPU core. "
        "The default is one worker process (<font face=\"Mono\">EEG_N_JOBS=1</font>) for deterministic, "
        "sandbox-friendly execution. On a normal workstation the variable can be set to a larger value "
        "(for example, <font face=\"Mono\">EEG_N_JOBS=-1</font>) to parallelise independent fits. The process "
        "does not require a GPU."
    )

    b.page_break()
    b.h1("3. Repository structure")
    b.code(
        "epileptic-seizure-eeg/\n"
        "|-- data/\n"
        "|   `-- raw/                 # gitignored: downloaded CSV and archive\n"
        "|   `-- processed/           # gitignored: extracted feature tables\n"
        "|-- figures/                 # report PNGs (generated)\n"
        "|-- reports/                 # the two PDF deliverables and build logs\n"
        "|-- results/                 # CSV/JSON result tables\n"
        "|-- scripts/\n"
        "|   `-- continue_experiments.py   # recovery utility after a checkpoint\n"
        "|-- src/\n"
        "|   |-- config.py            # paths, seed, labels, feature groups\n"
        "|   |-- download_data.py     # download and SHA-256 verification\n"
        "|   |-- data.py              # loading, recording groups, audit\n"
        "|   |-- preprocessing.py     # DC removal and Butterworth filter\n"
        "|   |-- features.py          # 42 time/frequency/wavelet features\n"
        "|   |-- modeling.py          # splits, classifiers, metrics, bootstrap\n"
        "|   |-- experiments.py       # full experiment run\n"
        "|   |-- figures.py           # report figures\n"
        "|   |-- report_context.py    # loads result files for the PDF builders\n"
        "|   |-- pdf_kit.py           # shared ReportLab layout helpers\n"
        "|   |-- build_course_report.py\n"
        "|   |-- build_code_documentation.py\n"
        "|   `-- build_reports.py     # build both PDFs\n"
        "|-- tests/test_pipeline.py\n"
        "|-- pytest.ini\n"
        "|-- requirements.txt\n"
        "|-- README.md\n"
        "`-- LICENSE"
    )
    b.p(
        "The raw CSV is not committed. The repository therefore stays small and avoids redistributing the "
        "source data; the download script and its checksum provide reproducibility."
    )

    b.h1("4. Data acquisition")
    b.p(
        "The primary source is the Kaggle distribution used in the course, "
        "https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition. The download method "
        "in <font face=\"Mono\">src.download_data</font> uses the Kaggle public API endpoint and verifies the "
        "resulting CSV with SHA-256. The UCI repository entry is "
        "https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition (DOI 10.24432/C5G308)."
    )
    b.p(
        "The CSV contains 11,500 rows, 178 signal columns, a label column, and an undocumented identifier "
        "column. The pipeline reconstructs 500 recording groups from the identifier column: the last token "
        "of identifiers such as X21.V1.791 identifies a group, while five groups lacking the final token are "
        "recovered from the preceding V-token. The resulting groups all contain 23 segments and a single "
        "label; there are 100 groups per class. The audit is implemented in "
        "<font face=\"Mono\">src.data</font> and its output is in <font face=\"Mono\">results/data_audit.json</font>."
    )
    b.p(
        "If the Kaggle endpoint is unavailable, download the CSV manually from the Kaggle or UCI page and "
        "place it at <font face=\"Mono\">data/raw/Epileptic Seizure Recognition.csv</font>. The script checks "
        "the expected SHA-256 hash (<font face=\"Mono\">" + ctx.audit["csv_sha256"] + "</font>)."
    )

    b.page_break()
    b.h1("5. Pipeline and methods")
    b.h2("5.1 Preprocessing and features")
    b.p(
        "Each segment is centred and filtered with a fourth-order zero-phase Butterworth band-pass at "
        "0.5–40 Hz. No per-segment z-scoring is applied, so absolute amplitude and power remain available. "
        "Features are computed independently per segment: 15 time-domain descriptors, 16 spectral descriptors "
        "(Welch PSD) and 11 wavelet descriptors (db4, four levels). The complete list is in "
        "<font face=\"Mono\">src/config.py</font> and <font face=\"Mono\">src/features.py</font>. The "
        "preprocessing sensitivity analysis shows that the additional filter is not necessary; the unfiltered "
        "variant (DC removal only) performs slightly better. The main pipeline keeps the filtered version as "
        "the pre-specified analysis and reports this comparison explicitly."
    )
    b.h2("5.2 Splits and metrics")
    b.p(
        "The primary split holds out 100 recording groups (2,300 segments) and trains on 400 groups (9,200 "
        "segments). The training groups are divided into five recording-grouped folds. Hyperparameters are "
        "selected on the training folds only; the test partition is used once. The binary task uses class "
        "weights, reports accuracy, balanced accuracy, seizure-class F1, macro-F1, ROC-AUC, average precision, "
        "sensitivity and specificity, and aggregates segment predictions to recordings by majority vote. The "
        "five-class extension reuses the binary-selected hyperparameters and reports macro-F1 and per-class "
        "metrics."
    )
    b.h2("5.3 Leakage audit and secondary analyses")
    b.p(
        "The leakage audit compares the primary recording-grouped split with a conventional random segment "
        "split. In the random split, the test set contains segments from recordings that also appear in the "
        "training set; the overlap fraction is reported. The binary F1 rises from "
        f"{f3(ctx.leakage_row('binary', 'recording_group')['test_f1_positive'])} to "
        f"{f3(ctx.leakage_row('binary', 'random_segment')['test_f1_positive'])} in the random split, showing "
        "why group-aware evaluation is essential. Feature-family ablation, permutation importance and a "
        "preprocessing sensitivity check are also produced by the experiment command."
    )

    b.h1("6. What the experiment writes")
    b.table(
        [
            ["Output", "Contents"],
            ["results/data_audit.json", "Dataset counts, group validation, integrity checks and SHA-256"],
            ["results/splits.csv", "Segment-level split and CV-fold assignment"],
            ["results/model_comparison_binary.csv", "Binary model comparison and selected hyperparameters"],
            ["results/model_comparison_multiclass.csv", "Five-class model comparison"],
            ["results/test_predictions_binary.csv", "Held-out scores for all four binary models"],
            ["results/feature_ablation_binary.csv", "Time/frequency/wavelet/combined ablation"],
            ["results/leakage_audit.csv", "Grouped vs random split results and overlap"],
            ["results/permutation_importance_binary.csv", "Permutation importance on the test set"],
            ["results/preprocessing_ablation.csv", "Filtered vs unfiltered features"],
            ["results/bootstrap_ci_*.csv", "Cluster-bootstrap confidence intervals"],
            ["figures/*.png", "Figures used by the course report"],
            ["reports/Course_Design_Report.pdf", "The 24-page course design report"],
            ["reports/Code_Documentation.pdf", "This document"],
        ],
        "Main output files. The two PDFs are generated from the same result files that the experiment writes.",
        col_widths_cm=[6.5, 10.0],
        small=True,
    )

    b.page_break()
    b.h1("7. Module reference")
    b.table(
        [
            ["Module", "Role"],
            ["src.config", "Central paths, seed, label map, bands and feature lists"],
            ["src.download_data", "Download, extract and SHA-256-check the public CSV"],
            ["src.data", "Load the CSV, reconstruct 500 recording groups, validate and audit"],
            ["src.preprocessing", "DC removal and zero-phase Butterworth band-pass"],
            ["src.features", "42 features per segment; feature-group helper"],
            ["src.modeling", "Grouped splits, CV folds, pipelines, metrics, bootstrap"],
            ["src.experiments", "Runs all models and secondary analyses, writes results"],
            ["src.figures", "Builds every report figure from the saved results"],
            ["src.report_context", "Loads results and exposes summary helpers for the PDFs"],
            ["src.pdf_kit", "Fonts, styles, tables, figures and page templates"],
            ["src.build_course_report", "Builds the course design report PDF"],
            ["src.build_code_documentation", "Builds this README/code documentation PDF"],
            ["src.build_reports", "Builds both PDFs in one command"],
            ["tests.test_pipeline", "Seven structural tests for data, splits and features"],
        ],
        "Module responsibilities. New analyses should read the cached result tables rather than re-running "
        "model training inside a plotting or report module.",
        col_widths_cm=[5.3, 11.2],
        small=True,
    )

    b.h1("8. Tests and validation")
    b.p(
        "Run the structural test suite with:"
    )
    b.code("python -m pytest -q")
    b.p(
        "The seven tests check the 11,500 × 178 data shape, the 500 recording groups of 23 segments, the "
        "label consistency, the 23 × 500 reconstruction rule, the disjointness of feature groups, feature "
        "finite values, zero recording overlap in the grouped split, expected overlap in the random split, "
        "and the absence of group leakage in every CV fold. The suite passed on the reported environment. "
        "The experiment itself also asserts these structural properties before writing results."
    )

    b.h1("9. Reproducibility notes")
    versions = package_versions()
    version_text = "; ".join(f"{name} {version}" for name, version in versions.items())
    b.p(
        f"Random seed 42; Python {ctx.software.get('python', '3.12')}; {version_text}. "
        "The split and folds are deterministic and stored in results/splits.csv. The test partition is never "
        "used for scaling, feature selection, hyperparameter tuning or model selection. The raw CSV is "
        "verified before use. The main accidental-leakage risk in this benchmark is the segment-level random "
        "split; the pipeline avoids it by splitting on recording groups."
    )
    b.p(
        "A checkpoint utility, <font face=\"Mono\">scripts/continue_experiments.py</font>, can resume after a "
        "completed binary/multiclass comparison. It is not needed for a normal run; the canonical entry point "
        "is <font face=\"Mono\">python -m src.experiments</font>. The full pipeline was run under the pinned "
        "package versions and the results in this repository are those of that run."
    )

    b.h1("10. Troubleshooting")
    b.bullets(
        [
            "If the download fails, download the CSV manually from Kaggle or UCI and place it at "
            "data/raw/Epileptic Seizure Recognition.csv; the loader checks the SHA-256.",
            "If joblib reports a Windows named-pipe permission error, keep EEG_N_JOBS=1 (the default). "
            "This environment blocks the process-based worker pools used by some parallel estimators.",
            "If a PDF build reports missing result files, run python -m src.experiments first. The report "
            "builders read the cached results and do not retrain models.",
            "If the figures are missing, run python -m src.figures; the report builder requires the PNGs.",
            "If the CSV hash changes, check that the file is the 11,500-row Kaggle/UCI release rather than "
            "a re-upload. The expected full hash is stored in src/config.py.",
        ]
    )

    b.h1("11. Data, ethics and licence")
    b.p(
        "The dataset is a public research benchmark. The study uses only the distributed, de-identified "
        "segments; no new human-subject data were collected. The results are not a clinical diagnostic "
        "claim and should not be used for patient care. The code is released under the MIT License. The "
        "dataset remains subject to the terms of its original distributors and the original Bonn study."
    )
    b.p(
        "Citation of the data: R. G. Andrzejak et al., Physical Review E 64, 061907 (2001); UCI Machine "
        "Learning Repository, Epileptic Seizure Recognition, doi:10.24432/C5G308; H. Shimanto, Kaggle "
        "Epileptic Seizure Recognition. The accompanying course report contains the full reference list."
    )

    output = REPORTS / "Code_Documentation.pdf"
    report = PdfReport(
        path=output,
        title="Code Documentation and README",
        author=STUDENT_NAME,
        subject="BMSP code documentation",
        header_left="Code documentation and README",
        header_right="EEG seizure recognition",
        footer_left=f"Repository: {REPOSITORY_URL}",
        cover_draw=draw_code_cover,
    )
    report.build(b.story)
    page_count, header = validate_pdf(output)
    print(f"wrote {output} ({page_count} pages, header {header})")


if __name__ == "__main__":
    build()
