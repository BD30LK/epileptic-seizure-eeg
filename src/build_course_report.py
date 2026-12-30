"""Build ``reports/Course_Design_Report.pdf`` from the saved results."""

from __future__ import annotations

import json
import textwrap
from typing import Any

import pandas as pd
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas as pdfcanvas

from .config import (
    ALL_FEATURES,
    COURSE_NAME,
    FIGURES,
    FREQ_FEATURES,
    LABEL_NAMES,
    PROJECT_TITLE,
    REPORT_DATE,
    REPORTS,
    REPOSITORY_URL,
    RESULTS,
    STUDENT_ID,
    STUDENT_NAME,
    TIME_FEATURES,
    WAVELET_FEATURES,
)
from .modeling import MODEL_DISPLAY_NAMES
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
from .report_context import (
    ReportContext,
    ci_phrase,
    f2,
    f3,
    load_context,
    package_versions,
    pct,
)


def _ref(refs: dict[str, int], key: str, prefix: str) -> str:
    return f"{prefix} {refs[key]}"


def _selected_mark(row: pd.Series, selected: dict[str, Any]) -> str:
    suffix = " (selected)" if row["model"] == selected["model"] else ""
    return f"{row['model_display']}{suffix}"


def _feature_names(features: list[str]) -> str:
    return ", ".join(features)


def _pretty_params(params: dict[str, Any]) -> str:
    pieces = []
    for key, value in params.items():
        clean = key.replace("clf__", "")
        if isinstance(value, float):
            pieces.append(f"{clean}={value:g}")
        else:
            pieces.append(f"{clean}={value}")
    return "; ".join(pieces)


def _ablation_row(ctx: ReportContext, feature_set: str) -> pd.Series:
    return ctx.ablation.loc[ctx.ablation["feature_set"] == feature_set].iloc[0]


def _confusion_pairs(frame: pd.DataFrame, n: int = 3) -> list[tuple[str, str, int]]:
    data = frame.copy()
    data = data.set_index("actual")
    data = data[[column for column in data.columns if str(column).startswith("Pred ")]]
    labels = [1, 2, 3, 4, 5]
    data.index = [f"True {label}" for label in labels]
    data.columns = labels
    pairs: list[tuple[str, str, int]] = []
    for true_label in labels:
        for predicted_label in labels:
            if true_label == predicted_label:
                continue
            value = int(data.loc[f"True {true_label}", predicted_label])
            pairs.append((str(true_label), str(predicted_label), value))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:n]


def draw_course_cover(canvas, doc) -> None:  # noqa: ANN001
    canvas.saveState()
    band_height = 12.8 * cm
    band_bottom = PAGE_HEIGHT - band_height
    canvas.setFillColor(TEAL)
    canvas.rect(0, band_bottom, PAGE_WIDTH, band_height, fill=1, stroke=0)
    canvas.setFillColor(GOLD)
    canvas.rect(0, band_bottom - 0.11 * cm, PAGE_WIDTH, 0.11 * cm, fill=1, stroke=0)

    canvas.setFillColor(WHITE)
    canvas.setFont(FONT_HEADING, 8.5)
    canvas.drawString(MARGIN_LEFT, PAGE_HEIGHT - 1.7 * cm, "BMSP  /  COURSE DESIGN REPORT")
    canvas.setFont(FONT_HEADING, 9)
    canvas.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, PAGE_HEIGHT - 1.7 * cm, "2026")

    canvas.setFont("HeadingBold", 20.5)
    title_lines = textwrap.wrap(PROJECT_TITLE, width=34)
    y = PAGE_HEIGHT - 4.0 * cm
    for line in title_lines:
        canvas.drawString(MARGIN_LEFT, y, line)
        y -= 0.82 * cm

    y -= 0.25 * cm
    canvas.setFont(FONT_HEADING, 10.4)
    subtitle = (
        "A reproducible signal-processing pipeline for the EEG Epileptic "
        "Seizure Recognition benchmark"
    )
    for line in textwrap.wrap(subtitle, width=58):
        canvas.drawString(MARGIN_LEFT, y, line)
        y -= 0.55 * cm

    y = band_bottom - 1.25 * cm
    canvas.setFillColor(MUTED)
    canvas.setFont(FONT_HEADING, 7.2)
    labels = ["COURSE", "STUDENT", "STUDENT ID"]
    values = [COURSE_NAME, STUDENT_NAME, STUDENT_ID]
    right_labels = ["DATE", "DATASET", "REPORT"]
    right_values = [
        REPORT_DATE,
        "Bonn EEG benchmark (UCI / Kaggle)",
        "Individual course design report",
    ]
    for label, value in zip(labels, values):
        canvas.setFillColor(MUTED)
        canvas.setFont(FONT_HEADING, 7.2)
        canvas.drawString(MARGIN_LEFT, y, label)
        canvas.setFillColor(DARK)
        canvas.setFont("Body", 10.2)
        canvas.drawString(MARGIN_LEFT, y - 0.63 * cm, value)
        y -= 1.35 * cm

    y = band_bottom - 1.25 * cm
    for label, value in zip(right_labels, right_values):
        canvas.setFillColor(MUTED)
        canvas.setFont(FONT_HEADING, 7.2)
        canvas.drawString(10.0 * cm, y, label)
        canvas.setFillColor(DARK)
        canvas.setFont("Body", 9.4)
        canvas.drawString(10.0 * cm, y - 0.63 * cm, value)
        y -= 1.35 * cm

    box_top = band_bottom - 5.9 * cm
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
        "All numerical results, figures and reproduction commands are provided in the accompanying code documentation.",
    )
    canvas.restoreState()


def add_front_matter(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    sel_b = ctx.binary_selected_row
    best_b = ctx.binary_best_test_row
    sel_m = ctx.multiclass_selected_row
    best_m = ctx.multiclass_best_test_row
    leak_b_group = ctx.leakage_row("binary", "recording_group")
    leak_b_random = ctx.leakage_row("binary", "random_segment")
    leak_m_group = ctx.leakage_row("multiclass", "recording_group")
    leak_m_random = ctx.leakage_row("multiclass", "random_segment")
    top_two = ", ".join(ctx.importance.head(2)["feature"].tolist())
    f1_min = ctx.binary["test_f1_positive"].min()
    f1_max = ctx.binary["test_f1_positive"].max()
    auc_min = ctx.binary["test_roc_auc"].min()
    auc_max = ctx.binary["test_roc_auc"].max()
    multi_max = ctx.multiclass["test_f1_macro"].max()
    combined_cv = _ablation_row(ctx, "combined")["cv_f1_positive_mean"]

    builder.h1("Abstract")
    abstract = (
        "Epilepsy is a chronic neurological disorder characterised by recurrent, unprovoked seizures. "
        "The Bonn EEG benchmark, distributed through UCI and Kaggle, is a widely used test bed for "
        "automated seizure detection, but its 11,500 one-second segments are derived from 500 longer "
        "recordings. Random segment splits can place different segments of the same recording in both "
        "training and test sets, inflating performance. This report develops and evaluates a reproducible "
        "pipeline that uses the dataset's undocumented identifier column to reconstruct 500 recording groups "
        "of 23 segments each. The pipeline combines a zero-phase 0.5–40 Hz band-pass filter, 42 interpretable "
        "time-, frequency- and wavelet-domain features, and four classifiers: logistic regression, an RBF "
        "support-vector machine, a random forest and histogram gradient boosting. A recording-level 80/20 split "
        "and five-fold grouped cross-validation are used for model development, with 100 recordings "
        "(2,300 segments) held out for final testing. Across the four classifiers, held-out seizure F1 ranged "
        f"from {f3(f1_min)} to {f3(f1_max)} (AUC {f3(auc_min)}–{f3(auc_max)}); the CV-selected "
        f"{sel_b['model_display']} reached F1 {f3(sel_b['test_f1_positive'])}, sensitivity "
        f"{f3(sel_b['test_sensitivity'])}, specificity {f3(sel_b['test_specificity'])} and AUC "
        f"{f3(sel_b['test_roc_auc'])}. A random segment split produced F1 {f3(leak_b_random['test_f1_positive'])} "
        f"versus {f3(leak_b_group['test_f1_positive'])} under recording grouping. Five-class macro-F1 reached "
        f"{f3(sel_m['test_f1_macro'])} for the CV-selected {sel_m['model_display']} and at most "
        f"{f3(multi_max)} across the four models. Feature-family ablation and permutation importance highlighted "
        f"{top_two}. The study provides a transparent baseline and shows that recording-aware evaluation is "
        "essential for credible performance estimates. The code and reproduction instructions are available in "
        f'the <a href="{REPOSITORY_URL}">public repository</a>.'
    )
    builder.p(abstract, style="abstract")
    builder.p(
        "<b>Keywords:</b> electroencephalography; epileptic seizure detection; signal processing; "
        "wavelet features; grouped validation; reproducibility.",
        style="small",
    )

    findings = (
        f"<b>Binary task.</b> Held-out seizure F1 ranged from {f3(f1_min)} to {f3(f1_max)}; "
        f"the CV-selected {sel_b['model_display']} reached F1 {f3(sel_b['test_f1_positive'])}, "
        f"AUC {f3(sel_b['test_roc_auc'])}. "
        f"<br/><b>Leakage audit.</b> A random segment split increased binary F1 from "
        f"{f3(leak_b_group['test_f1_positive'])} (recording-grouped) to "
        f"{f3(leak_b_random['test_f1_positive'])}; {pct(leak_b_random['fraction_test_segments_from_seen_recordings'])} "
        "of random-split test segments shared recordings with the training set. "
        f"<br/><b>Five-class task.</b> CV-selected {sel_m['model_display']} reached held-out macro-F1 "
        f"{f3(sel_m['test_f1_macro'])} (best {f3(multi_max)}). "
        f"<br/><b>Features.</b> Combined features reached grouped-CV F1 {f3(combined_cv)}; "
        f"the strongest permutation-importance features were {top_two}."
    )
    builder.callout("Key findings", findings)
    builder.page_break()


def add_introduction(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    builder.h1("1. Introduction")
    builder.h2("1.1 Background and motivation")
    builder.p(
        "Epilepsy is a chronic neurological disorder characterised by recurrent, unprovoked seizures. "
        "Scalp electroencephalography (EEG) is the most widely used non-invasive functional test for "
        "epilepsy: it records the summed postsynaptic activity of cortical neurons, and ictal events "
        "appear as abnormal, evolving patterns [4–6]. Visual review of long EEG records is time-consuming "
        "and subject to inter-rater variability, which has motivated automated seizure-detection methods "
        "[4–6]."
    )
    builder.p(
        "The Bonn EEG benchmark [1] is a widely used dataset for this problem. The version analysed here, "
        "distributed through the UCI Machine Learning Repository [2] and Kaggle [3], contains 11,500 "
        "one-second segments, each represented by 178 amplitude samples and one of five class labels. "
        "The 500 parent recordings are 23.6 s long; 23 segments of 178 samples are provided for each parent "
        "recording. The CSV does not contain a subject identifier, but its undocumented first column contains "
        "segment, version and recording-like tokens. Exploratory analysis of these tokens reveals a 23 × 500 "
        "structure that can be used to keep all segments of a recording on one side of a train/test split."
    )
    builder.p(
        "A substantial literature reports high accuracy on the Bonn benchmark using time-frequency, wavelet "
        "and entropy features [4–6]. Many published results, however, use a random segment-level split. "
        "Because segments from the same recording are highly related, such a split is not a test of "
        "generalisation to unseen recordings: the training and test sets may share much of the same signal "
        "source. This is a general concern whenever observations are clustered, and it is particularly easy "
        "to overlook with a CSV that has no explicit subject column. The current project therefore treats the "
        "evaluation protocol as part of the contribution, not as an implementation detail."
    )
    builder.p(
        "The objective is not to propose a new state-of-the-art architecture. It is to build a transparent, "
        "reproducible baseline for the Epileptic Seizure Recognition benchmark, to quantify the contribution "
        "of different feature families, and to show how evaluation choices change the conclusions. The "
        "five-class problem is studied as an extension of the primary binary seizure-versus-non-seizure task."
    )

    builder.h2("1.2 Research questions")
    builder.numbered(
        [
            "How accurately can an interpretable, hand-crafted feature pipeline separate seizure from "
            "non-seizure EEG segments when recording identity is respected?",
            "Which feature families and individual features contribute most, and how do four classifiers compare?",
            "How optimistic is a conventional random segment split relative to a recording-grouped split?",
            "How well does the same pipeline extend to five-class EEG state recognition, and what are its "
            "limitations?",
        ]
    )

    builder.h2("1.3 Contributions")
    builder.bullets(
        [
            "A validated reconstruction of 500 recording groups from the undocumented identifier column, "
            "used to prevent within-recording leakage; the reconstruction is verified by exact group sizes "
            "and label consistency.",
            "A complete, reproducible signal-processing pipeline: 0.5–40 Hz preprocessing, 42 time, frequency "
            "and wavelet features, and four classifiers with a fixed seed and public code.",
            "A systematic evaluation protocol: recording-grouped 80/20 split, grouped five-fold CV, feature-family "
            "ablation, permutation importance, cluster-bootstrap confidence intervals, a preprocessing sensitivity "
            "analysis and a random-split leakage audit.",
            "An honest five-class extension and a discussion of model-selection uncertainty, threshold effects and "
            "the gap between benchmark performance and clinical utility.",
        ]
    )

    builder.h2("1.4 Report structure")
    builder.p(
        "Section 2 describes the data, the label semantics and the reconstruction of recording groups. "
        "Section 3 details the pipeline, features, classifiers and evaluation protocol. Section 4 reports the "
        "binary and five-class results, the feature ablation, importance analysis and leakage audit. Section 5 "
        "discusses the findings and limitations, and Section 6 concludes. Appendices provide the special-group "
        "mapping, the complete feature list, additional results and reproduction instructions."
    )


def add_data_section(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    audit = ctx.audit
    builder.h1("2. Dataset and signal understanding")
    builder.h2("2.1 Source and acquisition")
    builder.p(
        "The signals are single-channel EEG segments from the Bonn benchmark [1], obtained from the UCI "
        "Machine Learning Repository [2] and the Kaggle mirror used in the course [3]. The parent recordings "
        "were acquired with a 128-channel amplifier, digitised with a 12-bit analogue-to-digital converter at "
        "173.61 Hz, and band-pass filtered at 0.53–40 Hz [1]. Each parent recording is 23.6 s long. The CSV "
        "contains 11,500 rows and 178 signal columns; each row is one segment with a label in 1–5. Table 1 "
        "summarises the data and the audit checks."
    )
    refs["table_dataset"] = builder.table(
        [
            ["Property", "Value"],
            ["Original source", "Bonn EEG benchmark [1]; UCI [2] and Kaggle [3] distributions"],
            ["CSV segments (rows)", f"{audit['n_segments']:,}"],
            ["Reconstructed recordings", f"{audit['n_recordings']:,}"],
            ["Segments per recording", str(audit["segments_per_recording_max"])],
            ["Classes / segments per class", f"5 / 2,300 each"],
            ["Samples per segment", str(audit["n_samples_per_segment"])],
            ["Sampling rate", f"{audit['sampling_rate_hz']} Hz"],
            ["Segment duration", f"{audit['segment_duration_s']:.3f} s (parent record 23.6 s)"],
            ["Signal channels", "1 (single-channel EEG per segment)"],
            ["Label range", "1–5"],
            ["Missing values / non-finite values", f"{audit['missing_values']} / {audit['nonfinite_signal_values']}"],
            ["Exact duplicate waveforms", str(audit["duplicate_waveforms"])],
            ["Flatline segments", str(audit["flatline_segments"])],
            ["Subject identifiers", "Not available in the CSV"],
            ["CSV SHA-256 (prefix)", f"{audit['csv_sha256'][:12]}…"],
        ],
        "Dataset summary and audit checks. The 178 samples span approximately 1.025 s at 173.61 Hz. "
        "The raw data are not redistributed with the code; the public download script retrieves and hashes the CSV.",
        col_widths_cm=[4.7, 11.7],
    )
    builder.p(
        "The class names used in this report follow the course slides and the UCI description [2]: class 1 is "
        "seizure activity, class 2 is EEG from a tumor region, class 3 is from a healthy area, class 4 is "
        "eyes-closed EEG and class 5 is eyes-open EEG. Classes 2–5 are therefore non-seizure states. The binary "
        "task maps class 1 to the positive (seizure) class and classes 2–5 to the negative class, giving a "
        "20% positive prevalence. This is an imbalanced binary problem even though the five-class problem is "
        "balanced."
    )

    builder.h2("2.2 Segment structure and label semantics")
    builder.p(
        "Table 2 gives the class composition. Every class contributes 2,300 segments from 100 reconstructed "
        "recordings. The mean segment standard deviation is highest for class 1 and lowest for class 5, which "
        "is consistent with the larger amplitudes visible in seizure segments. Absolute amplitude is therefore "
        "informative, but it is also a property of the recording source; this is precisely why the main "
        "evaluation uses recording-grouped splits."
    )
    per_class_rows = []
    for label in [1, 2, 3, 4, 5]:
        info = audit["per_class"][str(label)]
        per_class_rows.append(
            [
                str(label),
                LABEL_NAMES[label],
                str(info["recordings"]),
                f"{info['segments']:,}",
                f"{info['mean_amplitude_std']:.1f}",
            ]
        )
    refs["table_classes"] = builder.table(
        [["Label", "Interpreted state", "Recordings", "Segments", "Mean segment SD (a.u.)"]]
        + per_class_rows,
        "Class composition. Each label contributes 100 recordings and 2,300 segments; labels 2–5 are "
        "non-seizure states. The mean segment standard deviation is descriptive and was computed over all "
        "segments in the class.",
        col_widths_cm=[1.5, 5.4, 2.4, 2.5, 4.8],
        center_cols=[0, 2, 3, 4],
        right_cols=[],
    )
    refs["fig_dist"] = builder.figure(
        FIGURES / "fig_class_distribution.png",
        "Class distribution. Each class contributes 2,300 segments from 100 reconstructed recordings. "
        "The binary task aggregates classes 2–5 into one negative class.",
        width_cm=14.0,
    )
    builder.p(
        "Figure 1 shows the class counts and the label names. The task is a five-class problem when the "
        "five conditions are treated as distinct labels, but the primary research question concerns the "
        "clinically relevant binary distinction: seizure versus no seizure. Both views are reported because "
        "the five-class problem tests whether the features preserve finer-grained state information."
    )

    builder.h2("2.3 Recording-group reconstruction")
    builder.p(
        "The first CSV column contains strings such as <font face=\"Mono\">X21.V1.791</font> and "
        "<font face=\"Mono\">X8.V1</font>. The tokens are not described in the dataset card. The first token "
        "takes the values X1–X23, the final token identifies a group of 23 rows, and the middle token is "
        "usually V1. Treating the final token as a recording identifier yields 495 groups with 23 rows each; "
        "five additional groups lack the final token and are recovered from the preceding V-token. This "
        "produces exactly 500 groups of 23 segments. Every group contains exactly one label, every class "
        "contains exactly 100 groups, and each group contains the full set X1–X23. These independent checks "
        "support the interpretation that the groups are the 500 original recordings rather than an arbitrary "
        "partition."
    )
    builder.p(
        "The five special groups are V1 (class 5), V11 (class 4), V12 (class 3), V13 (class 2) and V14 "
        "(class 1). Their internal names are listed in Appendix A. The group labels are constant within a "
        "group, which is consistent with the original construction: each parent recording belongs to one "
        "class. The identifiers are not subject identifiers, and the CSV contains no subject column. We "
        "therefore use the term recording group, not subject. Subject-level leakage cannot be ruled out if "
        "several recordings originate from the same person."
    )
    builder.p(
        "This reconstruction is central to the evaluation. All main results keep every segment of a recording "
        "in a single train or test partition, and cross-validation is performed with whole recording groups. "
        "A conventional random segment split is used only in a separate leakage audit so that its optimism "
        "can be quantified rather than hidden."
    )

    builder.h2("2.4 Data quality and signal characteristics")
    builder.p(
        "The audit found no missing values, no non-finite signal values, no exact duplicate waveforms and no "
        "flatline segments. The parent recordings are already band-pass filtered by the data providers; the "
        "pipeline nevertheless applies a mild, zero-phase 0.5–40 Hz filter to guard against residual drift "
        "and to make the frequency range explicit. No per-segment amplitude normalisation is applied. This "
        "choice preserves absolute amplitude and power, which are informative for seizure segments, while "
        "feature scaling is performed only inside each classifier pipeline and only on training folds."
    )
    builder.p(
        "Figure 2 shows one representative segment per class, selected as the segment nearest the class "
        "median standard deviation. Class 1 shows the largest excursions. Figure 3 shows the mean Welch "
        "power spectral density (PSD) per class. The PSD is descriptive: the data have already been filtered, "
        "and the plot is intended to illustrate the broad spectral differences rather than to support a "
        "formal statistical claim."
    )
    refs["fig_waveforms"] = builder.figure(
        FIGURES / "fig_example_waveforms.png",
        "Representative raw EEG segments, one per class, chosen as the segment nearest the class median "
        "standard deviation. The seizure segment (class 1) has markedly larger amplitude excursions. "
        "Amplitudes are shown in dataset units.",
        width_cm=12.0,
    )
    refs["fig_psd"] = builder.figure(
        FIGURES / "fig_psd_by_class.png",
        "Mean Welch PSD per class, averaged over all segments. The shaded bands mark delta (0.5–4 Hz), "
        "theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) and gamma (30–40 Hz). The curves are descriptive.",
        width_cm=13.5,
    )
    builder.p(
        "Some practical implications follow from the data audit. First, the binary class imbalance (1:4) "
        "requires class-weighted training and F1 or recall-based reporting; accuracy alone would be "
        "misleading. Second, the five classes are balanced, so macro-F1 is an appropriate summary for the "
        "five-class extension. Third, the recording structure makes the random split unsuitable for the main "
        "evaluation. Finally, the data are a public, preprocessed benchmark rather than a prospectively "
        "collected clinical screening cohort; the results must be interpreted within that scope."
    )


def add_methodology(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    sel_b = ctx.binary_selected_row
    builder.h1("3. Methodology")
    builder.h2("3.1 Pipeline overview")
    builder.p(
        "The pipeline is organised into five stages (Figure 4): data mapping and audit, preprocessing, feature "
        "extraction, classification, and evaluation with analysis. Each stage is implemented in a separate "
        "module so that the process can be inspected and rerun from a single command. The split, feature "
        "scaling, model selection and test evaluation are kept strictly separate."
    )
    builder.h2("3.2 Preprocessing")
    builder.p(
        "Each segment is centred by subtracting its mean and then filtered with a fourth-order Butterworth "
        "band-pass filter (0.5–40 Hz) applied in second-order sections with zero-phase filtering. The "
        "zero-phase implementation avoids shifting the ECG-like waveform peaks; the 0.5–40 Hz range retains "
        "the delta through gamma content and removes residual baseline drift. The original recordings were "
        "already filtered at 0.53–40 Hz, so this extra step is a consistency check rather than a claim that "
        "the original data are raw. A sensitivity analysis without the additional filter is reported in "
        "Section 4.6."
    )
    builder.p(
        "No per-segment z-scoring is used. Seizure segments have systematically higher amplitude and power, "
        "and removing that information could remove a clinically relevant signal. The classifiers receive "
        "standardised features (<i>StandardScaler</i>, fitted only on the training fold) so that the "
        "regularisation and kernel scales are not dominated by feature units."
    )
    refs["fig_pipeline"] = builder.figure(
        FIGURES / "fig_pipeline.png",
        "Pipeline overview. The recording-grouped split is fixed before model training. The test partition "
        "is not used for preprocessing choices, hyperparameter selection or model selection.",
        width_cm=15.0,
    )

    builder.h2("3.3 Feature extraction")
    builder.p(
        "Forty-two features are computed independently for each segment in three families (Table 3). "
        "The time-domain family summarises amplitude, shape and signal complexity. It includes the raw "
        "DC offset, variance, minimum, maximum, peak-to-peak range, median, interquartile range, energy, "
        "skewness, excess kurtosis, zero-crossing rate, line length, the two Hjorth parameters and the crest "
        "factor. Let <i>x</i> be the preprocessed segment, Δ<i>x</i> its first difference and Var the "
        "variance. The Hjorth parameters are"
    )
    builder.p(
        "<i>mobility</i> = √(Var(Δ<i>x</i>) / Var(<i>x</i>)), &nbsp;&nbsp; "
        "<i>complexity</i> = <i>mobility</i>(Δ<i>x</i>) / <i>mobility</i>(<i>x</i>).",
        style="equation",
    )
    builder.p(
        "The frequency-domain family uses Welch's PSD with a 128-sample Hann window, 64-sample overlap and "
        "256-point FFT. The five EEG bands are delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta "
        "(13–30 Hz) and gamma (30–40 Hz). For each band we store the log10 absolute power and the share of "
        "the total 0.5–40 Hz power. We also store the spectral centroid, bandwidth, normalised spectral "
        "entropy, 95% spectral edge, spectral flatness and dominant frequency. For PSD <i>P</i>(<i>f</i>), "
        "the centroid and entropy are"
    )
    builder.p(
        "centroid = Σ<sub>f</sub> <i>f</i> <i>P</i>(<i>f</i>) / Σ<sub>f</sub> <i>P</i>(<i>f</i>), &nbsp;&nbsp; "
        "<i>H</i> = −Σ<sub>f</sub> <i>p</i><sub>f</sub> log <i>p</i><sub>f</sub> / log <i>K</i>,",
        style="equation",
    )
    builder.p(
        "where <i>p</i><sub>f</sub> = <i>P</i>(<i>f</i>) / Σ<sub>g</sub> <i>P</i>(<i>g</i>) and <i>K</i> is "
        "the number of frequency bins. The wavelet family uses a four-level discrete wavelet decomposition "
        "with the Daubechies-4 (<i>db4</i>) wavelet and symmetric extension. For each level <i>j</i>, the "
        "energy is the sum of squared detail coefficients; the approximation A4 energy is treated as a fifth "
        "component. We store the five absolute energies, the five relative energies and the normalised "
        "wavelet entropy"
    )
    builder.p(
        "<i>E</i><sub>j</sub> = Σ<sub>k</sub> <i>d</i><sub>j,k</sub><sup>2</sup>, &nbsp;&nbsp; "
        "<i>p</i><sub>j</sub> = <i>E</i><sub>j</sub> / Σ<sub>m</sub> <i>E</i><sub>m</sub>, &nbsp;&nbsp; "
        "<i>H</i><sub>w</sub> = −Σ<sub>j</sub> <i>p</i><sub>j</sub> log <i>p</i><sub>j</sub> / log 5.",
        style="equation",
    )
    builder.p(
        "All finite values are retained; no feature selection is applied before training. Feature-family "
        "ablation (Section 3.5) and permutation importance (Section 3.5) are used to understand which feature "
        "groups and individual features matter. The complete list of 42 features is given in Appendix B."
    )
    refs["table_features"] = builder.table(
        [
            ["Feature family", "Count", "Examples of included descriptors"],
            [
                "Time domain",
                str(len(TIME_FEATURES)),
                "DC offset; variance; extrema; peak-to-peak; median; IQR; energy; skewness; kurtosis; "
                "zero-crossing rate; line length; Hjorth mobility/complexity; crest factor",
            ],
            [
                "Frequency domain",
                str(len(FREQ_FEATURES)),
                "log and relative band powers for delta, theta, alpha, beta and gamma; spectral centroid; "
                "bandwidth; entropy; 95% edge; flatness; dominant frequency",
            ],
            [
                "Wavelet domain",
                str(len(WAVELET_FEATURES)),
                "db4 detail energies D1–D4, approximation A4 energy, relative energies and wavelet entropy",
            ],
            ["Total", str(len(ALL_FEATURES)), "Complete list in Appendix B"],
        ],
        "Feature families and feature counts. Features are computed independently for each segment.",
        col_widths_cm=[3.2, 1.5, 11.8],
        center_cols=[1],
    )

    builder.h2("3.4 Classifiers and hyperparameters")
    builder.p(
        "Four classifiers are compared: logistic regression as a linear baseline, a radial-basis-function "
        "support-vector machine (SVM) as a kernel method, a random forest (RF) as a bagged tree ensemble and "
        "histogram gradient boosting (HGB) as a boosted tree ensemble. All models use the same preprocessing "
        "pipeline. Class weights are set to balance the binary classes: <i>balanced</i> for logistic "
        "regression, the SVM and HGB, and <i>balanced_subsample</i> for the RF. The five-class models use the "
        "same weights; because the five classes are balanced, this does not change their prior."
    )
    builder.p(
        "Hyperparameters are selected with five-fold recording-grouped cross-validation on the training "
        "partition, maximising F1 for the seizure class in the binary task and macro-F1 in the five-class "
        "task. The configuration space is deliberately compact (Table 4). The held-out test partition is not "
        "used for training, scaling, feature selection or hyperparameter selection. The best configuration "
        "for each classifier is then refitted on the full training partition and evaluated once on the "
        "held-out recordings."
    )
    grid_rows = []
    grid_descriptions = {
        "logistic": "C ∈ {0.01, 0.1, 1, 10}; L2 penalty",
        "svm": "C ∈ {0.1, 1, 10, 100}; RBF γ ∈ {scale, 0.01, 0.1}",
        "random_forest": "max_features ∈ {sqrt, 0.3}; 500 trees",
        "hist_gradient_boosting": "learning rate ∈ {0.05, 0.1}; max leaf nodes ∈ {15, 31}; 300 iterations",
    }
    for _, row in ctx.binary.iterrows():
        params = json.loads(row["best_params"])
        grid_rows.append([row["model_display"], grid_descriptions[row["model"]], _pretty_params(params)])
    refs["table_grid"] = builder.table(
        [["Model", "Search space", "Selected on grouped CV"]] + grid_rows,
        "Hyperparameter grids. The selected configuration for each classifier is the one with the best "
        "grouped-CV score. Fixed settings include class weighting and a radial basis function kernel for "
        "the SVM. The same configurations are reused for the five-class extension.",
        col_widths_cm=[3.1, 8.2, 5.2],
    )

    builder.h2("3.5 Evaluation protocol")
    builder.p(
        "The 500 recording groups are divided 80/20, stratified by class: 400 training recordings "
        "(9,200 segments) and 100 test recordings (2,300 segments, 20 per class). This is a recording-level "
        "split, not a segment-level split: all 23 segments of a recording remain in one partition. The "
        "training recordings are further divided into five recording-grouped folds with class stratification. "
        "Each fold contains 80 recordings (16 per class), and the fold indices are fixed for all models. "
        "The test recordings are used only at the final evaluation stage."
    )
    builder.p(
        "For the binary task we report accuracy, balanced accuracy, F1 for the seizure class, macro-F1, "
        "ROC-AUC, average precision (area under the precision–recall curve), sensitivity and specificity. "
        "For the five-class task we report accuracy, balanced accuracy, macro-F1 and per-class F1. Because "
        "each test recording contributes 23 correlated segments, we additionally aggregate segment "
        "predictions to one prediction per recording by majority vote; this recording-level metric is a "
        "more conservative summary of recording classification. We also report 95% confidence intervals from "
        "a cluster bootstrap that resamples the 100 held-out recordings with replacement (1,000 resamples). "
        "This accounts for the fact that the segments are not independent observations."
    )
    builder.p(
        "Three secondary analyses support the main comparison. First, feature-family ablation repeats the "
        "selected binary model with time-only, frequency-only, wavelet-only and combined feature sets, using "
        "the same folds and test split. Second, permutation importance is calculated on the held-out test "
        "segments by permuting each feature ten times and recording the drop in F1. Third, preprocessing "
        "sensitivity repeats the selected binary model with and without the additional 0.5–40 Hz filter."
    )
    builder.p(
        "The leakage audit compares the main recording-grouped split with a conventional stratified random "
        "segment split of the same total size. In the random split, segments from the same recording can "
        "appear in both training and test sets. We quantify both the performance difference and the fraction "
        "of random-split test segments whose recording also occurs in training. The random split is used "
        "only as an audit; it is not the primary evaluation."
    )
    builder.p(
        "All reported differences are descriptive. No feature selection or hyperparameter search was "
        "performed on the test set. The five-class extension reuses the binary-selected configurations "
        "(no separate five-class grid search); its results should therefore be interpreted as an exploratory "
        "extension rather than an independently optimised benchmark."
    )

    builder.h2("3.6 Reproducibility and software")
    versions = package_versions()
    builder.p(
        "The analysis was implemented in Python 3.12 with NumPy, pandas, SciPy, scikit-learn [7], PyWavelets "
        "[9] and Matplotlib. The random seed is fixed at 42 for the split, the group folds and the model "
        "initialisations. The raw CSV is verified against a SHA-256 checksum before use. The code, tests, "
        "the download script and the full set of result files are available in the public repository "
        f"({REPOSITORY_URL}). Appendix D lists the exact commands and package versions. The classification "
        "pipeline uses scikit-learn's grouped splitters, column-standardising pipelines and deterministic "
        "classifier defaults; the results should be reproducible with the pinned requirements file."
    )
    builder.p(
        "Data availability: the dataset is public. The repository does not redistribute the raw CSV; "
        "<font face=\"Mono\">src.download_data</font> retrieves the public file, checks its SHA-256 hash and "
        "extracts the CSV. Code availability: the repository contains the complete pipeline and both PDF "
        "builders."
    )


def add_results(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    sel_b = ctx.binary_selected_row
    best_b = ctx.binary_best_test_row
    sel_m = ctx.multiclass_selected_row
    best_m = ctx.multiclass_best_test_row
    leak_b_group = ctx.leakage_row("binary", "recording_group")
    leak_b_random = ctx.leakage_row("binary", "random_segment")
    leak_m_group = ctx.leakage_row("multiclass", "recording_group")
    leak_m_random = ctx.leakage_row("multiclass", "random_segment")
    f1_min, f1_max = ctx.binary["test_f1_positive"].min(), ctx.binary["test_f1_positive"].max()
    auc_min, auc_max = ctx.binary["test_roc_auc"].min(), ctx.binary["test_roc_auc"].max()
    f1_ci = ci_phrase(ctx, "binary", "f1_positive")

    builder.h1("4. Results")
    builder.h2("4.1 Binary seizure detection")
    builder.p(
        "Table 5 summarises grouped cross-validation and held-out test performance for the four classifiers. "
        "The CV-selected model was "
        f"{sel_b['model_display']} with a mean CV F1 of {f3(sel_b['cv_f1_positive_mean'])} "
        f"± {f3(sel_b['cv_f1_positive_std'])}. On the held-out recordings it achieved F1 "
        f"{f3(sel_b['test_f1_positive'])} ({f1_ci}), accuracy {pct(sel_b['test_accuracy'])}, sensitivity "
        f"{f3(sel_b['test_sensitivity'])}, specificity {f3(sel_b['test_specificity'])}, ROC-AUC "
        f"{f3(sel_b['test_roc_auc'])} and average precision {f3(sel_b['test_average_precision'])}. "
        f"The best held-out F1 was {f3(best_b['test_f1_positive'])} from "
        f"{best_b['model_display']}. Across all four classifiers, held-out F1 ranged from "
        f"{f3(f1_min)} to {f3(f1_max)} and ROC-AUC from {f3(auc_min)} to {f3(auc_max)}."
    )
    refs["table_binary"] = builder.table(
        [
            [
                "Model",
                "CV F1",
                "Test F1",
                "Test acc.",
                "AUC",
                "Sens.",
                "Spec.",
                "Rec. acc.",
            ]
        ]
        + [
            [
                _selected_mark(row, ctx.selected_binary),
                f"{row['cv_f1_positive_mean']:.3f} ± {row['cv_f1_positive_std']:.3f}",
                f3(row["test_f1_positive"]),
                pct(row["test_accuracy"]),
                f3(row["test_roc_auc"]),
                f3(row["test_sensitivity"]),
                f3(row["test_specificity"]),
                pct(row["recording_accuracy"]),
            ]
            for _, row in ctx.binary.iterrows()
        ],
        "Binary classification results. CV F1 is the mean ± standard deviation over five recording-grouped "
        "folds. Test metrics are computed once on the 100 held-out recordings (2,300 segments). Rec. acc. is "
        "the accuracy after majority vote within each held-out recording. The row marked (selected) has the "
        "highest grouped-CV F1; the best held-out F1 can come from another row.",
        col_widths_cm=[3.3, 1.8, 1.55, 1.55, 1.3, 1.3, 1.3, 1.65],
        center_cols=[1, 2, 3, 4, 5, 6, 7],
        small=True,
    )
    builder.p(
        f"The selected {sel_b['model_display']} made {int(sel_b['test_fn'])} false negatives and "
        f"{int(sel_b['test_fp'])} false positives out of 2,300 segments. Its recording-level accuracy was "
        f"{pct(sel_b['recording_accuracy'])}: {int(round(sel_b['recording_accuracy'] * 100))} of 100 "
        "recordings were classified correctly after majority vote. The SVM and logistic regression each "
        "classified all 100 test recordings correctly, whereas the random forest classified 98. The "
        "difference between segment-level and recording-level behavior illustrates why both views are "
        "reported: isolated segment errors can be absorbed by the 23-segment majority vote, but they also "
        "highlight the threshold sensitivity of a segment-level decision rule. No post-hoc threshold "
        "tuning was applied; the default decision boundary of each classifier was used."
    )
    builder.p(
        "The CV-selected model and the best held-out model were not the same: the "
        f"{sel_b['model_display']} had the highest CV F1 while the {best_b['model_display']} had the highest "
        "held-out F1. The CV standard deviations (about 0.009–0.015) and the test-set confidence interval "
        "overlap, so the ranking should not be over-interpreted. ROC-AUC was uniformly high, indicating that "
        "the feature representation carries strong ranking information; the F1 differences are more about "
        "the operating point than about separability. This distinction is discussed further in Section 5."
    )
    refs["fig_binary_models"] = builder.figure(
        FIGURES / "fig_binary_models.png",
        "Binary model comparison. Bars show grouped five-fold CV F1 (mean with fold standard deviation) and "
        "held-out test F1. The CV-selected model was selected without using the test set.",
        width_cm=14.0,
    )
    refs["fig_roc"] = builder.figure(
        FIGURES / "fig_roc_pr.png",
        "Held-out ROC curves (a) and precision–recall curves (b) for the four binary models. The dashed "
        "horizontal line in (b) is the 20% positive prevalence. The SVM score is a decision margin; the "
        "other scores are predicted probabilities. All curves use a monotone score.",
        width_cm=14.5,
    )
    refs["fig_conf_binary"] = builder.figure(
        FIGURES / "fig_confusion_binary.png",
        "Confusion matrix for the CV-selected binary model on the held-out segments. Cells show counts "
        "and row percentages.",
        width_cm=7.0,
        max_height_cm=7.0,
    )

    builder.h2("4.2 Feature-family ablation")
    time_row = _ablation_row(ctx, "time")
    freq_row = _ablation_row(ctx, "frequency")
    wavelet_row = _ablation_row(ctx, "wavelet")
    combined_row = _ablation_row(ctx, "combined")
    builder.p(
        "Table 6 and Figure 8 show the selected binary classifier re-trained with each feature family. "
        f"The combined set achieved grouped-CV F1 {f3(combined_row['cv_f1_positive_mean'])} and held-out F1 "
        f"{f3(combined_row['test_f1_positive'])}. Time-only features reached CV F1 "
        f"{f3(time_row['cv_f1_positive_mean'])} and test F1 {f3(time_row['test_f1_positive'])}; "
        f"frequency-only features reached {f3(freq_row['cv_f1_positive_mean'])} and "
        f"{f3(freq_row['test_f1_positive'])}; wavelet-only features reached "
        f"{f3(wavelet_row['cv_f1_positive_mean'])} and {f3(wavelet_row['test_f1_positive'])}. "
        "The comparison is descriptive; the feature families are not independent, since band power, "
        "amplitude and wavelet energy all respond to the same high-amplitude ictal patterns."
    )
    refs["table_ablation"] = builder.table(
        [
            ["Feature set", "Features", "CV F1", "Test F1", "Test acc.", "Test AUC"]
        ]
        + [
            [
                row["feature_set"],
                str(int(row["n_features"])),
                f"{row['cv_f1_positive_mean']:.3f} ± {row['cv_f1_positive_std']:.3f}",
                f3(row["test_f1_positive"]),
                pct(row["test_accuracy"]),
                f3(row["test_roc_auc"]),
            ]
            for _, row in ctx.ablation.iterrows()
        ],
        "Feature-family ablation for the selected binary model. Each row uses the same folds, training "
        "partition, hyperparameters and held-out recordings; only the feature columns change.",
        col_widths_cm=[2.8, 1.2, 2.2, 1.8, 1.8, 1.8],
        center_cols=[1, 2, 3, 4, 5],
    )
    refs["fig_ablation"] = builder.figure(
        FIGURES / "fig_feature_ablation.png",
        "Feature-family ablation. Grouped-CV F1 (mean with fold standard deviation) and held-out test F1 "
        "for time-only, frequency-only, wavelet-only and combined features.",
        width_cm=13.5,
    )

    builder.h2("4.3 Permutation importance")
    top_features = ctx.importance.head(8)
    names = ", ".join(f"<font face=\"Mono\">{row.feature}</font>" for row in top_features.itertuples())
    builder.p(
        f"Figure 9 shows the 15 largest permutation importances for the selected binary model on the "
        f"held-out test segments. The strongest features were {names if names else 'not available'}. "
        "Permutation importance measures the drop in F1 when a feature is randomly permuted while the rest "
        "of the model is held fixed. Time, frequency and wavelet features all appear near the top, "
        "indicating that the representation is genuinely multi-domain rather than relying on a single "
        "feature family. Because several features are correlated, individual importances should be read "
        "alongside the ablation in Table 6; a strong feature can mask a correlated but equally informative "
        "feature."
    )
    refs["fig_importance"] = builder.figure(
        FIGURES / "fig_permutation_importance.png",
        "Permutation importance on the held-out binary test set (10 repeats; error bars show one standard "
        "deviation). Colors indicate feature family.",
        width_cm=13.5,
    )

    builder.h2("4.4 Five-class recognition")
    builder.p(
        "Table 7 summarises the five-class extension. The CV-selected model was "
        f"{sel_m['model_display']} with grouped-CV macro-F1 {f3(sel_m['cv_f1_macro_mean'])} "
        f"± {f3(sel_m['cv_f1_macro_std'])}; its held-out macro-F1 was {f3(sel_m['test_f1_macro'])}, "
        f"accuracy {pct(sel_m['test_accuracy'])} and recording-level accuracy {pct(sel_m['recording_accuracy'])}. "
        f"The best held-out macro-F1 was {f3(best_m['test_f1_macro'])} from {best_m['model_display']}. "
        "The five-class task is substantially harder than the binary task. The best held-out macro-F1 is "
        f"{f3(best_m['test_f1_macro'])}, compared with binary F1 up to {f3(f1_max)}. This is expected: the "
        "non-seizure classes are themselves different EEG states, and the features must preserve those "
        "differences as well as detect the ictal state."
    )
    refs["table_multi"] = builder.table(
        [
            ["Model", "CV macro-F1", "Test macro-F1", "Test acc.", "Bal. acc.", "Rec. acc."]
        ]
        + [
            [
                _selected_mark(row, ctx.selected_multiclass),
                f"{row['cv_f1_macro_mean']:.3f} ± {row['cv_f1_macro_std']:.3f}",
                f3(row["test_f1_macro"]),
                pct(row["test_accuracy"]),
                pct(row["test_balanced_accuracy"]),
                pct(row["recording_accuracy"]),
            ]
            for _, row in ctx.multiclass.iterrows()
        ],
        "Five-class results. Grouped-CV and held-out metrics use the same protocol as the binary task. "
        "The five-class hyperparameters were selected on the binary task and reused; no separate five-class "
        "search was performed.",
        col_widths_cm=[3.2, 2.4, 2.1, 1.6, 1.6, 1.6],
        center_cols=[1, 2, 3, 4, 5],
    )
    class_names = [f"{label} · {LABEL_NAMES[label]}" for label in [1, 2, 3, 4, 5]]
    pairs = _confusion_pairs(ctx.confusion_multiclass, n=3)
    pair_text = "; ".join(
        f"true {LABEL_NAMES[int(t)]} → predicted {LABEL_NAMES[int(p)]} ({v} segments)"
        for t, p, v in pairs
    )
    builder.p(
        "The confusion matrix in Figure 10 shows that the classes are not confused uniformly. The largest "
        f"off-diagonal cells were: {pair_text}. The seizure class remains the best-recognised state, while "
        "the tumor-region and healthy-area classes are the main source of ambiguity. The five-class "
        "per-class metrics are reported in Appendix C. The lower five-class performance is consistent with "
        "the feature-family ablation: the combined features are useful, but the finer boundary between "
        "non-seizure states is harder to capture with 42 hand-crafted descriptors."
    )
    refs["fig_conf_multi"] = builder.figure(
        FIGURES / "fig_confusion_multiclass.png",
        "Confusion matrix for the CV-selected five-class model on the held-out segments. Cells show counts "
        "and row percentages.",
        width_cm=10.0,
        max_height_cm=10.0,
    )
    builder.p(
        "The model selected by CV and the best held-out model again differed, this time by only "
        f"{abs(sel_m['test_f1_macro'] - best_m['test_f1_macro']):.3f} macro-F1. Given the CV standard "
        "deviations of roughly 0.01–0.02, this is not a meaningful ranking difference. The five-class "
        "results should be read as a difficulty check, not as a claim that one classifier is intrinsically "
        "superior."
    )

    builder.h2("4.5 Leakage audit")
    builder.p(
        "Table 8 compares the primary recording-grouped split with a random segment split. For the binary "
        f"task, the random split produced F1 {f3(leak_b_random['test_f1_positive'])} versus "
        f"{f3(leak_b_group['test_f1_positive'])} under recording grouping; for the five-class task, the "
        f"corresponding macro-F1 values were {f3(leak_m_random['test_f1_macro'])} and "
        f"{f3(leak_m_group['test_f1_macro'])}. In the random split, "
        f"{pct(leak_b_random['fraction_test_segments_from_seen_recordings'])} of test segments came from "
        "recordings that also appeared in the training set, compared with 0% for the recording-grouped "
        "split. The random split also has more distinct recordings in its test set (each contributing only "
        "a few segments), so the two test sets are not directly exchangeable; this is precisely why it is "
        "not a valid estimate of performance on unseen recordings."
    )
    refs["table_leakage"] = builder.table(
        [
            ["Task", "Split", "Test acc.", "Test F1*", "Test AUC", "Test recordings", "Overlap"]
        ]
        + [
            [
                row["task"],
                "random segment" if row["split"] == "random_segment" else "recording group",
                pct(row["test_accuracy"]),
                f3(row["test_f1_positive"] if row["task"] == "binary" else row["test_f1_macro"]),
                f3(row["test_roc_auc"]) if row["task"] == "binary" else "—",
                str(int(row["n_test_recordings"])),
                pct(row["fraction_test_segments_from_seen_recordings"]),
            ]
            for _, row in ctx.leakage.iterrows()
        ],
        "Leakage audit. F1* is seizure-class F1 for the binary task and macro-F1 for the five-class task; "
        "AUC is reported for the binary task. Overlap is the fraction of test segments whose recording also "
        "occurs in the training split. All rows use the selected model for the corresponding task.",
        col_widths_cm=[2.1, 2.6, 1.4, 1.4, 1.5, 1.8, 1.4],
        center_cols=[2, 3, 4, 5, 6],
    )
    refs["fig_leakage"] = builder.figure(
        FIGURES / "fig_leakage_audit.png",
        "Leakage audit. Binary scores use seizure-class F1; five-class scores use macro-F1. A random segment "
        "split reports higher scores while placing segments of the same recording in both partitions.",
        width_cm=13.0,
    )

    builder.h2("4.6 Preprocessing sensitivity")
    bandpass_row = ctx.preprocessing.loc[
        ctx.preprocessing["preprocessing"] == "bandpass_0.5_40Hz"
    ].iloc[0]
    unfiltered_row = ctx.preprocessing.loc[
        ctx.preprocessing["preprocessing"] == "unfiltered_dc_removed"
    ].iloc[0]
    builder.p(
        "Table 9 compares the selected binary model with and without the additional 0.5–40 Hz filter. "
        f"Grouped-CV F1 was {f3(bandpass_row['cv_f1_positive_mean'])} with the filter and "
        f"{f3(unfiltered_row['cv_f1_positive_mean'])} without it; held-out F1 was "
        f"{f3(bandpass_row['test_f1_positive'])} and {f3(unfiltered_row['test_f1_positive'])}, respectively. "
        "The unfiltered variant was slightly better on both cross-validation and the held-out set. The "
        "original recordings were already filtered at 0.53–40 Hz, so the additional filter is not necessary "
        "and may slightly degrade the representation, for example through short-segment edge effects. "
        "Because the primary pipeline was fixed before the test set was inspected, the filtered version is "
        "retained as the pre-specified main analysis and the unfiltered variant is reported as a sensitivity "
        "check; switching to it after seeing the test results would introduce a post-hoc choice. The "
        "practical implication is that the supplied band-limited signals can be used directly in a future "
        "version of the pipeline."
    )
    refs["table_preprocessing"] = builder.table(
        [
            ["Preprocessing", "CV F1", "Test F1", "Test acc.", "Test AUC"]
        ]
        + [
            [
                "0.5–40 Hz band-pass" if row["preprocessing"] == "bandpass_0.5_40Hz" else "unfiltered (DC removed)",
                f"{row['cv_f1_positive_mean']:.3f} ± {row['cv_f1_positive_std']:.3f}",
                f3(row["test_f1_positive"]),
                pct(row["test_accuracy"]),
                f3(row["test_roc_auc"]),
            ]
            for _, row in ctx.preprocessing.iterrows()
        ],
        "Preprocessing sensitivity for the selected binary model. The unfiltered variant still removes each "
        "segment's DC offset; all other settings are unchanged.",
        col_widths_cm=[4.6, 2.6, 1.8, 1.8, 1.8],
        center_cols=[1, 2, 3, 4],
    )

    builder.h2("4.7 Error analysis")
    builder.p(
        f"At the segment level the selected {sel_b['model_display']} produced {int(sel_b['test_fn'])} "
        f"false negatives and {int(sel_b['test_fp'])} false positives. False negatives were therefore the "
        "dominant error type, which is consistent with the lower sensitivity relative to specificity and "
        "with the 1:4 class imbalance. The recording-level majority vote reduced the severity of most "
        "segment errors; nevertheless, one seizure recording was misclassified as non-seizure. The SVM and "
        "logistic regression classified all 100 recordings correctly, while the random forest classified "
        "98, illustrating the instability of a single segment-level operating point."
    )
    builder.p(
        "The high AUC and average precision show that the models rank seizure segments well; the remaining "
        "binary errors are largely a threshold and calibration issue. A clinically oriented system would "
        "choose an operating point from a validation set, report sensitivity at a fixed false-positive rate, "
        "and evaluate on a prospective cohort. This project does not make such a clinical claim; it reports "
        "the default operating points of the trained classifiers and uses F1 to make the class imbalance "
        "visible. Representative false positives and false negatives are shown in Appendix C."
    )

    builder.h2("4.8 Summary of results")
    builder.p(
        f"In summary, the binary task reached held-out F1 up to {f3(f1_max)} and ROC-AUC up to "
        f"{f3(auc_max)}; the CV-selected model reached F1 {f3(sel_b['test_f1_positive'])} and AUC "
        f"{f3(sel_b['test_roc_auc'])}. The five-class task reached macro-F1 up to {f3(best_m['test_f1_macro'])}. "
        f"The feature ablation showed that the combined representation was strongest (CV F1 "
        f"{f3(combined_row['cv_f1_positive_mean'])}), with time, frequency and wavelet features contributing "
        "different views of the same signal. The random-split audit produced a higher binary F1 than the "
        f"recording-grouped split ({f3(leak_b_random['test_f1_positive'])} versus "
        f"{f3(leak_b_group['test_f1_positive'])}), confirming that the evaluation design matters. The "
        "preprocessing sensitivity check showed that the additional filter was not necessary; the "
        "unfiltered variant performed slightly better."
    )


def add_discussion(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    sel_b = ctx.binary_selected_row
    best_b = ctx.binary_best_test_row
    sel_m = ctx.multiclass_selected_row
    best_m = ctx.multiclass_best_test_row
    leak_b_group = ctx.leakage_row("binary", "recording_group")
    leak_b_random = ctx.leakage_row("binary", "random_segment")
    leak_m_group = ctx.leakage_row("multiclass", "recording_group")
    leak_m_random = ctx.leakage_row("multiclass", "random_segment")
    sensitivity_gap = abs(sel_b["test_sensitivity"] - best_b["test_sensitivity"]) * 100.0
    builder.h1("5. Discussion")
    builder.h2("5.1 What the results show")
    builder.p(
        "The binary task is highly separable with compact hand-crafted features: all four classifiers reached "
        f"held-out ROC-AUC of at least {f3(ctx.binary['test_roc_auc'].min())}, and the best held-out seizure "
        f"F1 was {f3(best_b['test_f1_positive'])}. The CV-selected {sel_b['model_display']} reached F1 "
        f"{f3(sel_b['test_f1_positive'])} and AUC {f3(sel_b['test_roc_auc'])}. This is broadly consistent with "
        "the literature on Bonn EEG, where time-frequency and wavelet features are known to be discriminative "
        "[4–6]. The result should not be read as a new state of the art: it is a transparent baseline that "
        "matches the high separability expected for this benchmark."
    )
    builder.p(
        "The more important finding is methodological. The model chosen by grouped CV was not the best on the "
        "held-out test set in either task: the SVM had the highest binary test F1, and the random forest had "
        "the highest five-class test macro-F1, although both margins were small. The CV standard deviations "
        "and the bootstrap intervals overlap, so the ranking of classifiers is unstable. Reporting multiple "
        "models, cross-validation variability and confidence intervals is therefore preferable to presenting "
        f"a single 'best' number. The CV-selected {sel_b['model_display']} is used for the ablation and "
        "leakage audit only as a consistent reference; it should not be interpreted as a uniquely superior model."
    )
    builder.p(
        "The preprocessing sensitivity check is a further methodological result. The unfiltered variant "
        "(DC removal only) slightly outperformed the additional 0.5–40 Hz filter, which is consistent with "
        "the fact that the distributed data are already band-limited. The main analysis keeps the "
        "pre-specified filtered pipeline and reports the comparison transparently; a future version should "
        "start from the supplied signals and omit the second filter."
    )
    builder.h2("5.2 The value of recording-aware evaluation")
    builder.p(
        "The leakage audit quantifies a substantial evaluation effect: the random split raised binary F1 "
        f"from {f3(leak_b_group['test_f1_positive'])} to {f3(leak_b_random['test_f1_positive'])} and "
        f"five-class macro-F1 from {f3(leak_m_group['test_f1_macro'])} to {f3(leak_m_random['test_f1_macro'])}. "
        "In the random split, essentially every test recording also contributed segments to training. A "
        "segment-level random split is therefore not a test of generalisation to unseen recordings. This "
        "explains why performance reported on this benchmark can be optimistic. The reconstruction from the "
        "undocumented identifier column may be specific to this release, but the broader lesson applies to "
        "any clustered biomedical dataset: if the sampling unit is a recording or a subject, the split must "
        "respect that unit."
    )
    builder.p(
        "The result also identifies the limits of the grouping. The CSV has no subject identifier, so two "
        "recordings from the same person can still be split across training and test. The 500 recordings may "
        "not represent 500 independent patients; the original Bonn data were collected from a small number of "
        "individuals. Recording-level evaluation is therefore an improvement, not a guarantee of subject-level "
        "independence. An external validation set with patient identifiers would be needed to establish "
        "clinical generalisation."
    )
    builder.h2("5.3 Features, interpretability and model behaviour")
    builder.p(
        "The combined feature set was the strongest in the ablation, and the permutation importance placed "
        "time, frequency and wavelet descriptors near the top. This is consistent with the physiology: ictal "
        "EEG changes amplitude, rhythmicity and spectral composition, and wavelet energies capture "
        "scale-dependent burst structure. The strongest features were "
        + ", ".join(
            ctx.importance.head(4)["feature"].map(
                lambda value: f'<font face="Mono">{value}</font>'
            ).tolist()
        )
        + ". Several of these features are correlated, so a causal reading of a single feature is not "
        "warranted; the multi-domain result is more robust than any individual ranking."
    )
    builder.p(
        "Absolute amplitude and power are informative in this benchmark. Seizure segments have higher "
        "variance and energy, and the class-conditioned PSD differs across classes. This may be partly a "
        "property of the original recording conditions and the selection of segments. The recording-grouped "
        "split removes the most obvious form of leakage, but amplitude differences could still reflect "
        "subject- or session-specific factors. A model intended for a new clinical population should be "
        "validated on amplitude-normalised and raw-amplitude variants, and should be calibrated on the target "
        "cohort. No amplitude normalisation was used in the main pipeline because the benchmark is a "
        "seizure-detection task and amplitude is clinically relevant."
    )
    builder.p(
        f"The binary F1 was lower for the CV-selected {sel_b['model_display']} than its AUC would suggest. "
        f"The {sel_b['model_display']} had high specificity but lower sensitivity, and the default threshold "
        "produced more false negatives than false positives. "
        f"The {best_b['model_display']}, by contrast, achieved higher recall at a small cost in specificity. "
        "This is an operating-point choice, not a difference in ranking ability. The threshold was not tuned; "
        "a validation-set threshold search, cost-sensitive learning, or a calibration step would be "
        "appropriate if the intended application prioritised sensitivity. The high specificity is attractive "
        "for screening-like use, but the "
        f"{sensitivity_gap:.1f} percentage-point difference in sensitivity between "
        f"{sel_b['model_display']} and {best_b['model_display']} would matter in a real triage setting."
    )
    builder.h2("5.4 Five-class recognition")
    builder.p(
        "The five-class task is much harder than the binary task. The best held-out macro-F1 was "
        f"{f3(best_m['test_f1_macro'])} (from the {best_m['model_display']}); the CV-selected "
        f"{sel_m['model_display']} reached {f3(sel_m['test_f1_macro'])} with recording-level accuracy "
        f"{pct(sel_m['recording_accuracy'])}. The "
        "confusion matrix shows that the main difficulty is distinguishing tumor-region and healthy-area "
        "EEG from each other and from the eye-state classes, not recognising seizure activity. This is "
        "consistent with the label semantics: classes 2–5 are all non-seizure but differ in recording region "
        "and eye state, and those differences are subtler than the ictal versus interictal contrast. The "
        "five-class extension therefore serves as a difficulty check rather than a deployable state "
        "classifier."
    )
    builder.p(
        "The five-class experiment reused the binary-selected hyperparameters and did not perform a separate "
        "search. The reported macro-F1 is lower than binary F1 and should be interpreted as an exploratory "
        "result. The difference between CV-selected and best-test models was negligible. A full five-class "
        "search, with per-class thresholding and cost-sensitive evaluation, could improve the results but "
        "would also increase the risk of overfitting the small held-out set. The current protocol deliberately "
        "keeps the two tasks comparable."
    )
    builder.h2("5.5 Limitations")
    builder.bullets(
        [
            "No subject identifiers are available. Recording-grouped validation removes within-recording "
            "leakage, but subject-level leakage across different recordings cannot be excluded.",
            "The data are a preprocessed, publicly available benchmark with 500 recordings. The number of "
            "independent subjects is unknown and may be small; the test set contains only 100 recordings.",
            "The 1-s segments are short relative to the 23.6-s parent recordings, and the original acquisition "
            "context (electrodes, subjects, clinical state) is not available in the CSV. The study is not a "
            "clinical validation.",
            "The five-class hyperparameters were selected on the binary task. A separately optimised "
            "five-class model, threshold tuning or a cost-sensitive objective could change the results.",
            "The confidence intervals describe sampling variability of recordings in this test set, not "
            "dataset shift, subject variability or measurement error. A single 80/20 split was used; repeated "
            "grouped splits would give a more complete picture.",
            "The features are hand-crafted and the classifiers are standard. Deep learning or larger feature "
            "sets were not explored. The goal was interpretability and a reproducible baseline, not an "
            "exhaustive benchmark.",
            "No post-hoc probability calibration or threshold optimisation was applied. The F1 and "
            "sensitivity values therefore reflect default operating points and may underestimate what a "
            "calibrated system could achieve.",
        ]
    )
    builder.h2("5.6 Future work")
    builder.p(
        "Future work should start with subject-level splits if a data source with patient identifiers can be "
        "obtained, followed by external validation on an independent cohort. A continuous-recording "
        "evaluation would test whether the 1-s segment model remains useful when decisions must be made on "
        "longer windows with temporal context. Model calibration, threshold selection at a fixed "
        "false-positive rate and cost-sensitive learning are natural next steps, particularly because the "
        "current sensitivity–specificity trade-off depends on the default threshold. Deep learning could be "
        "compared on the same grouped split, but only if it is evaluated with the same protocol; otherwise "
        "the comparison would repeat the leakage problem. Finally, transparent reporting of data "
        "reconstruction, split design and confidence intervals should be treated as a minimum standard for "
        "these benchmarks."
    )


def add_conclusion(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    sel_b = ctx.binary_selected_row
    best_b = ctx.binary_best_test_row
    sel_m = ctx.multiclass_selected_row
    best_m = ctx.multiclass_best_test_row
    builder.h1("6. Conclusion")
    builder.p(
        "This project delivered a complete, reproducible signal-processing pipeline for the Epileptic Seizure "
        "Recognition benchmark. The key data-understanding result was the reconstruction of 500 recording "
        "groups of 23 segments from an undocumented identifier column, which made a leakage-aware evaluation "
        "possible. The pipeline combined a 0.5–40 Hz band-pass filter, 42 time-, frequency- and "
        "wavelet-domain features, and four classifiers under a recording-grouped protocol."
    )
    builder.p(
        "The binary task achieved held-out F1 up to "
        f"{f3(best_b['test_f1_positive'])} and ROC-AUC up to {f3(ctx.binary['test_roc_auc'].max())}. The "
        f"CV-selected {sel_b['model_display']} reached F1 {f3(sel_b['test_f1_positive'])} and AUC "
        f"{f3(sel_b['test_roc_auc'])}. The five-class task reached a held-out macro-F1 of "
        f"{f3(best_m['test_f1_macro'])}; the CV-selected {sel_m['model_display']} reached "
        f"{f3(sel_m['test_f1_macro'])}. The random-split audit gave higher scores than the recording-grouped "
        "split, providing direct evidence that segment-level random splits can overstate performance. The "
        "feature-family ablation and permutation importance showed complementary value across time, "
        "frequency and wavelet descriptors. The preprocessing sensitivity check showed that the additional "
        "filter was not necessary and that the unfiltered variant performed slightly better."
    )
    builder.p(
        "The practical conclusion is that the evaluation unit matters as much as the classifier. On this "
        "benchmark, a hidden recording structure can inflate results; a recording-aware split is simple to "
        "implement once the identifiers are understood and is essential for credible performance claims. The "
        "pipeline is intentionally modest and interpretable, and the accompanying repository contains the "
        "full code, tests, result files and instructions needed to reproduce both PDF deliverables."
    )
    builder.p(
        f"The public repository is available at <a href=\"{REPOSITORY_URL}\">{REPOSITORY_URL}</a>. "
        "The repository does not redistribute the raw EEG data; the download script retrieves and verifies "
        "the public CSV."
    )


def add_references(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    builder.h1("References")
    references = [
        "[1] R. G. Andrzejak, K. Lehnertz, F. Mormann, C. Rieke, P. David, and C. E. Elger, "
        "“Indications of nonlinear deterministic and finite-dimensional structures in time series of brain "
        "electrical activity: Dependence on recording region and brain state,” <i>Physical Review E</i>, "
        "vol. 64, no. 6, art. 061907, 2001, doi: 10.1103/PhysRevE.64.061907.",
        "[2] UCI Machine Learning Repository, “Epileptic Seizure Recognition,” dataset ID 388, "
        "doi: 10.24432/C5G308, accessed 30 December 2026. "
        "https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition.",
        "[3] H. Shimanto, “Epileptic Seizure Recognition,” Kaggle, accessed 30 December 2026. "
        "https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition.",
        "[4] A. T. Tzallas, M. G. Tsipouras, and D. I. Fotiadis, “Epileptic seizure detection in EEGs using "
        "time-frequency analysis,” <i>IEEE Transactions on Information Technology in Biomedicine</i>, "
        "vol. 13, no. 5, pp. 703–710, 2009, doi: 10.1109/TITB.2009.2017939.",
        "[5] U. R. Acharya, S. V. Sree, A. P. C. Alvin, R. Yanti, and J. S. Suri, “Application of non-linear "
        "and wavelet based features for the automated identification of epileptic EEG signals,” "
        "<i>International Journal of Neural Systems</i>, vol. 22, no. 2, art. 1250002, 2012, "
        "doi: 10.1142/S0129065712500025.",
        "[6] O. Faust, U. R. Acharya, H. Adeli, and A. Adeli, “Wavelet-based EEG processing for computer-aided "
        "seizure detection and epilepsy diagnosis,” <i>Seizure</i>, vol. 26, pp. 56–64, 2015, "
        "doi: 10.1016/j.seizure.2015.01.012.",
        "[7] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” <i>Journal of Machine Learning "
        "Research</i>, vol. 12, pp. 2825–2830, 2011.",
        "[8] P. Virtanen et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” "
        "<i>Nature Methods</i>, vol. 17, pp. 261–272, 2020, doi: 10.1038/s41592-019-0686-2.",
        "[9] G. R. Lee, R. Gommers, F. Waselewski, K. Wohlfahrt, and A. O'Leary, “PyWavelets: A Python "
        "package for wavelet analysis,” <i>Journal of Open Source Software</i>, vol. 4, no. 36, art. 1237, "
        "2019, doi: 10.21105/joss.01237.",
        "[10] C. R. Harris et al., “Array programming with NumPy,” <i>Nature</i>, vol. 585, pp. 357–362, "
        "2020, doi: 10.1038/s41586-020-2649-2.",
        "[11] W. McKinney, “Data structures for statistical computing in Python,” in <i>Proceedings of the "
        "9th Python in Science Conference</i>, pp. 56–61, 2010.",
    ]
    for entry in references:
        builder.p(entry, style="reference")


def add_appendices(builder: ContentBuilder, ctx: ReportContext, refs: dict[str, int]) -> None:
    builder.page_break()
    builder.h1("Appendix A. Recording-group reconstruction")
    builder.p(
        "The final token of the identifier column yields 495 recording groups. Five groups lack that token; "
        "the preceding token was used. All 500 groups contain 23 segments and a single class label. The five "
        "special groups and their labels are shown in Table 10. The names are the internal identifiers that "
        "result from the parsing rule; they are not clinical identifiers."
    )
    refs["table_special"] = builder.table(
        [["Internal group", "Class", "Segments"]]
        + [
            [group, f"{label} · {LABEL_NAMES[label]}", "23"]
            for group, label in sorted(ctx.audit["special_group_labels"].items())
        ],
        "The five recording groups whose original identifier lacks a final numeric token.",
        col_widths_cm=[5.5, 7.0, 3.0],
        center_cols=[2],
    )

    builder.h1("Appendix B. Complete feature list")
    builder.p(
        "The 42 features are listed below in the order used by the code. All are computed independently for "
        "each 178-sample segment. Time-domain features use the preprocessed segment; the DC offset is the "
        "mean of the raw segment because centring removes it."
    )
    refs["table_feature_list"] = builder.table(
        [
            ["Family", "N", "Features"],
            ["Time", str(len(TIME_FEATURES)), _feature_names(TIME_FEATURES)],
            ["Frequency", str(len(FREQ_FEATURES)), _feature_names(FREQ_FEATURES)],
            ["Wavelet", str(len(WAVELET_FEATURES)), _feature_names(WAVELET_FEATURES)],
        ],
        "Complete feature list. The total is 42 features (15 time + 16 frequency + 11 wavelet).",
        col_widths_cm=[2.0, 0.8, 13.8],
        small=True,
        center_cols=[1],
    )

    builder.h1("Appendix C. Additional results")
    selected_per_class = ctx.per_class.loc[
        ctx.per_class["model"] == ctx.selected_multiclass["model"]
    ].copy()
    refs["table_per_class"] = builder.table(
        [["Class", "Precision", "Recall", "F1", "Support"]]
        + [
            [
                f"{int(row['label'])} · {LABEL_NAMES[int(row['label'])]}",
                f3(row["precision"]),
                f3(row["recall"]),
                f3(row["f1"]),
                str(int(row["support"])),
            ]
            for _, row in selected_per_class.iterrows()
        ],
        "Per-class held-out metrics for the CV-selected five-class model.",
        col_widths_cm=[6.0, 2.3, 2.3, 2.0, 2.0],
        center_cols=[1, 2, 3, 4],
    )
    ci_rows = []
    for frame, task in [
        (ctx.bootstrap_binary, "binary"),
        (ctx.bootstrap_multiclass, "multiclass"),
    ]:
        for _, row in frame.iterrows():
            ci_rows.append(
                [
                    task,
                    row["metric"],
                    f3(row["lower"]),
                    f3(row["upper"]),
                ]
            )
    refs["table_bootstrap"] = builder.table(
        [["Task", "Metric", "Lower 95%", "Upper 95%"]] + ci_rows,
        "Cluster-bootstrap 95% confidence intervals from 1,000 resamples of the 100 held-out recordings. "
        "The intervals reflect recording sampling variability and are wider than naive segment-level intervals.",
        col_widths_cm=[3.0, 4.0, 3.0, 3.0],
        center_cols=[2, 3],
    )
    refs["fig_feature_dist"] = builder.figure(
        FIGURES / "fig_feature_distributions.png",
        "Distributions of the four highest-ranked permutation-importance features by class. A logarithmic "
        "scale is used where the feature spans more than two orders of magnitude.",
        width_cm=13.5,
        max_height_cm=13.5,
    )
    refs["fig_errors"] = builder.figure(
        FIGURES / "fig_error_examples.png",
        "Examples of held-out segments misclassified by the selected binary model. Titles identify the true "
        "and predicted labels. The examples are illustrative, not a complete error analysis.",
        width_cm=13.5,
        max_height_cm=11.0,
    )
    refs["fig_multi_models"] = builder.figure(
        FIGURES / "fig_multiclass_models.png",
        "Five-class model comparison: grouped-CV macro-F1 (mean with fold standard deviation) and held-out "
        "macro-F1.",
        width_cm=13.5,
    )

    builder.h1("Appendix D. Reproducibility and code availability")
    versions = package_versions()
    version_text = "; ".join(f"{name} {version}" for name, version in versions.items())
    builder.p(
        "The public repository contains the complete source, tests, figures, result tables and both PDF "
        f"builders. The repository URL is <a href=\"{REPOSITORY_URL}\">{REPOSITORY_URL}</a>. The raw EEG "
        "data are not committed; the download script retrieves the public CSV and verifies its SHA-256 "
        f"hash (<font face=\"Mono\">{ctx.audit['csv_sha256']}</font>)."
    )
    builder.p("Minimal reproduction sequence from the repository root:")
    builder.code(
        "python -m venv .venv\n"
        "pip install -r requirements.txt\n"
        "python -m src.download_data\n"
        "python -m src.experiments\n"
        "python -m src.figures\n"
        "python -m src.build_reports\n"
    )
    builder.p(
        f"Software: Python {ctx.software.get('python', '3.12')}; {version_text}. "
        f"Random seed: {ctx.software.get('random_seed', '42')}. "
        "The grouped split and folds are fixed and deterministic. The test partition is not used during "
        "model selection. The pipeline does not require a GPU; the experiments are CPU-only."
    )
    builder.p(
        "The code documentation PDF explains the module structure, command-line usage, outputs and "
        "troubleshooting in more detail. Both PDFs are generated from the same result files. The source "
        "repository includes the README, requirements, tests and the two report builders."
    )
    builder.p(
        "Data citation: Andrzejak et al. [1]; UCI Machine Learning Repository [2]; Kaggle distribution [3]. "
        "The code is released under the MIT License. The raw dataset remains subject to the terms of its "
        "original distributors; it is not redistributed here."
    )


def build() -> None:
    ctx = load_context()
    styles = make_styles()
    builder = ContentBuilder(styles)
    refs: dict[str, int] = {}

    add_front_matter(builder, ctx, refs)
    add_introduction(builder, ctx, refs)
    add_data_section(builder, ctx, refs)
    add_methodology(builder, ctx, refs)
    add_results(builder, ctx, refs)
    add_discussion(builder, ctx, refs)
    add_conclusion(builder, ctx, refs)
    add_references(builder, ctx, refs)
    add_appendices(builder, ctx, refs)

    output = REPORTS / "Course_Design_Report.pdf"
    report = PdfReport(
        path=output,
        title=PROJECT_TITLE,
        author=STUDENT_NAME,
        subject="BMSP course design report",
        header_left="Interpretable EEG seizure recognition",
        header_right="BMSP course design report",
        footer_left=f"Code: {REPOSITORY_URL}",
        cover_draw=draw_course_cover,
    )
    report.build(builder.story)
    page_count, header = validate_pdf(output)
    print(f"wrote {output} ({page_count} pages, header {header})")


if __name__ == "__main__":
    build()
