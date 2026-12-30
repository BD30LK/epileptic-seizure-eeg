"""Generate all report figures from the saved results and dataset."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.signal import welch
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from .config import (
    ALL_FEATURES,
    FIGURES,
    FS,
    LABEL_NAMES,
    RESULTS,
    SEIZURE_LABEL,
    TIME_FEATURES,
    FREQ_FEATURES,
    WAVELET_FEATURES,
    ensure_directories,
)
from .data import load_dataset

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)

CLASS_COLORS = {
    1: "#D55E00",
    2: "#E69F00",
    3: "#009E73",
    4: "#56B4E9",
    5: "#0072B2",
}
CLASS_SHORT = {
    1: "Seizure",
    2: "Tumor",
    3: "Healthy",
    4: "Eyes closed",
    5: "Eyes open",
}
MODEL_COLORS = {
    "logistic": "#0072B2",
    "svm": "#009E73",
    "random_forest": "#E69F00",
    "hist_gradient_boosting": "#CC79A7",
}
MODEL_ORDER = ["logistic", "svm", "random_forest", "hist_gradient_boosting"]

PRETTY_NAMES = {
    "dc_offset": "DC offset",
    "variance": "variance",
    "min": "minimum",
    "max": "maximum",
    "peak_to_peak": "peak-to-peak",
    "median": "median",
    "iqr": "interquartile range",
    "energy": "energy",
    "skewness": "skewness",
    "kurtosis": "kurtosis",
    "zero_crossing_rate": "zero-crossing rate",
    "line_length": "line length",
    "hjorth_mobility": "Hjorth mobility",
    "hjorth_complexity": "Hjorth complexity",
    "crest_factor": "crest factor",
    "spectral_centroid": "spectral centroid",
    "spectral_bandwidth": "spectral bandwidth",
    "spectral_entropy": "spectral entropy",
    "spectral_edge_95": "95% spectral edge",
    "spectral_flatness": "spectral flatness",
    "dominant_frequency": "dominant frequency",
    "wavelet_entropy": "wavelet entropy",
}
for band, symbol in {
    "delta": "δ",
    "theta": "θ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
}.items():
    PRETTY_NAMES[f"log_bandpower_{band}"] = f"log {symbol}-band power"
    PRETTY_NAMES[f"rel_bandpower_{band}"] = f"relative {symbol}-band power"
for level in [1, 2, 3, 4]:
    PRETTY_NAMES[f"wavelet_energy_d{level}"] = f"wavelet D{level} energy"
    PRETTY_NAMES[f"wavelet_rel_d{level}"] = f"wavelet D{level} relative energy"
PRETTY_NAMES["wavelet_energy_a4"] = "wavelet A4 energy"
PRETTY_NAMES["wavelet_rel_a4"] = "wavelet A4 relative energy"


def _pretty(feature: str) -> str:
    return PRETTY_NAMES.get(feature, feature.replace("_", " "))


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def _read_results(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def _read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _group_of(feature: str) -> str:
    if feature in TIME_FEATURES:
        return "time"
    if feature in FREQ_FEATURES:
        return "frequency"
    if feature in WAVELET_FEATURES:
        return "wavelet"
    return "other"


def plot_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        (
            "Data mapping and audit",
            "500 recordings × 23 segments\n5 classes · 178 samples per segment",
            "#D9F0EC",
        ),
        (
            "Preprocessing",
            "DC removal\n0.5–40 Hz zero-phase band-pass",
            "#D5E8F2",
        ),
        (
            "Feature extraction",
            "time 15 · frequency 16 · wavelet 11\n42 features per segment",
            "#EEE2F0",
        ),
        (
            "Classification",
            "logistic regression · SVM-RBF\nrandom forest · histogram gradient boosting",
            "#F6E6C9",
        ),
        (
            "Evaluation and analysis",
            "recording-grouped CV · held-out test\nleakage audit · ablations · importance",
            "#F2DCD6",
        ),
    ]
    box_height = 0.125
    gap = 0.06
    top = 0.97
    left = 0.13
    width = 0.74
    for index, (title, detail, facecolor) in enumerate(stages):
        y_top = top - index * (box_height + gap)
        y_bottom = y_top - box_height
        box = FancyBboxPatch(
            (left, y_bottom),
            width,
            box_height,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            linewidth=0.8,
            edgecolor="#52616B",
            facecolor=facecolor,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(
            left + width / 2,
            y_bottom + 0.084,
            title,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=9.0,
            fontweight="bold",
            color="#23313A",
        )
        ax.text(
            left + width / 2,
            y_bottom + 0.036,
            detail,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=7.0,
            color="#33424C",
            linespacing=1.35,
        )
        if index < len(stages) - 1:
            next_top = y_top - (box_height + gap)
            arrow = FancyArrowPatch(
                (0.5, y_bottom - 0.004),
                (0.5, next_top + 0.004),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.9,
                color="#52616B",
                transform=ax.transAxes,
            )
            ax.add_patch(arrow)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    _save(fig, "fig_pipeline.png")


def plot_class_distribution(dataset) -> None:
    meta = dataset.meta
    counts = meta["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    bars = ax.bar(
        [f"{label}\n{LABEL_NAMES[label]}" for label in counts.index],
        counts.values,
        color=[CLASS_COLORS[label] for label in counts.index],
        width=0.68,
        edgecolor="white",
    )
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 35,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#23313A",
        )
    ax.set_ylabel("Number of segments")
    ax.set_ylim(0, 2700)
    ax.set_xlabel("Class (label code)")
    ax.set_title("2,300 segments per class; 100 recordings per class", loc="left")
    fig.tight_layout()
    _save(fig, "fig_class_distribution.png")


def _typical_segment_index(signals: np.ndarray, class_std: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(class_std - target)))


def plot_example_waveforms(dataset) -> None:
    signals = dataset.signals
    meta = dataset.meta
    fig, axes = plt.subplots(5, 1, figsize=(6.4, 5.8), sharex=True)
    time = np.arange(signals.shape[1]) / FS
    for label, ax in zip(range(1, 6), axes):
        class_mask = meta["label"].to_numpy() == label
        class_signals = signals[class_mask]
        class_std = class_signals.std(axis=1)
        target = float(np.median(class_std))
        local_index = _typical_segment_index(class_signals, class_std, target)
        global_index = int(np.where(class_mask)[0][local_index])
        ax.plot(time, signals[global_index], color=CLASS_COLORS[label], linewidth=0.75)
        ax.set_title(
            f"{label} · {LABEL_NAMES[label]}  (segment {meta.iloc[global_index]['segment_id']})",
            loc="left",
            fontsize=8.5,
            pad=2,
        )
        ax.set_ylabel("a.u.", fontsize=7.5)
        ax.tick_params(axis="both", labelsize=7)
        ax.set_xlim(0, time[-1])
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.6)
    _save(fig, "fig_example_waveforms.png")


def plot_psd(dataset) -> None:
    signals = dataset.signals
    labels = dataset.meta["label"].to_numpy()
    psd_by_class: dict[int, list[np.ndarray]] = {label: [] for label in range(1, 6)}
    freqs_reference = None
    for signal, label in zip(signals, labels):
        centered = signal - signal.mean()
        freqs, psd = welch(
            centered,
            fs=FS,
            window="hann",
            nperseg=128,
            noverlap=64,
            nfft=256,
            detrend=False,
            scaling="density",
        )
        if freqs_reference is None:
            freqs_reference = freqs
        psd_by_class[int(label)].append(psd)
    mask = (freqs_reference >= 0.5) & (freqs_reference <= 40.0)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for label in range(1, 6):
        mean_psd = np.mean(np.asarray(psd_by_class[label]), axis=0)
        ax.plot(
            freqs_reference[mask],
            10.0 * np.log10(mean_psd[mask] + 1e-12),
            label=f"{label} · {LABEL_NAMES[label]}",
            color=CLASS_COLORS[label],
            linewidth=1.1,
        )
    for low, high in [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40)]:
        ax.axvspan(low, high, color="#5B8FA8", alpha=0.045, linewidth=0)
    for position, name in [(2.2, "δ"), (6, "θ"), (10.5, "α"), (21.5, "β"), (35, "γ")]:
        ax.text(position, 0.985, name, ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7, color="#52616B")
    ax.set_xlim(0.5, 40)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Welch PSD (dB/Hz)")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        fontsize=7.0,
    )
    fig.tight_layout()
    _save(fig, "fig_psd_by_class.png")


def plot_feature_distributions(dataset) -> None:
    features = pd.read_csv(RESULTS.parent / "data" / "processed" / "features_bandpass.csv")
    importance_path = RESULTS / "permutation_importance_binary.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        selected_features = importance.sort_values("importance_mean", ascending=False)["feature"].head(4).tolist()
    else:
        selected_features = ["variance", "log_bandpower_alpha", "wavelet_entropy", "line_length"]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.8))
    frame = features.copy()
    frame["label"] = dataset.meta["label"].to_numpy()
    for feature, ax in zip(selected_features, axes.ravel()):
        values = frame[feature].to_numpy()
        positive = np.all(values > 0)
        ratio = values.max() / max(values.min(), 1e-12) if positive else 1.0
        use_log = bool(positive and ratio > 100)
        plot_frame = pd.DataFrame(
            {
                "label": [f"{i} · {CLASS_SHORT[i]}" for i in frame["label"]],
                feature: np.log10(values) if use_log else values,
            }
        )
        order = [f"{i} · {CLASS_SHORT[i]}" for i in [1, 2, 3, 4, 5]]
        sns.boxplot(
            data=plot_frame,
            x="label",
            y=feature,
            hue="label",
            hue_order=order,
            order=order,
            palette=[CLASS_COLORS[i] for i in [1, 2, 3, 4, 5]],
            legend=False,
            ax=ax,
            width=0.58,
            linewidth=0.7,
            fliersize=0,
        )
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=25, labelsize=7)
        ax.set_ylabel(_pretty(feature) + (" (log10)" if use_log else ""), fontsize=8)
        title = _pretty(feature)
        title = title[0].upper() + title[1:]
        ax.set_title(f"{title} by class", loc="left", fontsize=8.5)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    _save(fig, "fig_feature_distributions.png")


def plot_binary_models() -> None:
    table = _read_results("model_comparison_binary.csv")
    table = table.set_index("model").loc[MODEL_ORDER].reset_index()
    labels = table["model_display"].tolist()
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.bar(
        x - width / 2,
        table["cv_f1_positive_mean"],
        width=width,
        yerr=table["cv_f1_positive_std"],
        capsize=3,
        color="#7FB8C9",
        edgecolor="white",
        label="Grouped 5-fold CV F1",
    )
    ax.bar(
        x + width / 2,
        table["test_f1_positive"],
        width=width,
        color="#0072B2",
        edgecolor="white",
        label="Held-out test F1",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("F1 score (seizure class)")
    ax.set_ylim(0.85, 1.0)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )
    for index, row in enumerate(table.itertuples()):
        cv_value = row.cv_f1_positive_mean
        cv_std = row.cv_f1_positive_std
        test_value = row.test_f1_positive
        ax.text(index - width / 2, cv_value + cv_std + 0.004, f"{cv_value:.3f}", ha="center", fontsize=6.8)
        ax.text(index + width / 2, test_value + 0.004, f"{test_value:.3f}", ha="center", fontsize=6.8)
    fig.tight_layout()
    _save(fig, "fig_binary_models.png")


def plot_multiclass_models() -> None:
    table = _read_results("model_comparison_multiclass.csv")
    table = table.set_index("model").loc[MODEL_ORDER].reset_index()
    labels = table["model_display"].tolist()
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.bar(
        x - width / 2,
        table["cv_f1_macro_mean"],
        width=width,
        yerr=table["cv_f1_macro_std"],
        capsize=3,
        color="#F2C78F",
        edgecolor="white",
        label="Grouped 5-fold CV macro-F1",
    )
    ax.bar(
        x + width / 2,
        table["test_f1_macro"],
        width=width,
        color="#E69F00",
        edgecolor="white",
        label="Held-out test macro-F1",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Macro-F1 (five classes)")
    ax.set_ylim(0.5, 0.8)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )
    for index, row in enumerate(table.itertuples()):
        cv_value = row.cv_f1_macro_mean
        cv_std = row.cv_f1_macro_std
        test_value = row.test_f1_macro
        ax.text(index - width / 2, cv_value + cv_std + 0.004, f"{cv_value:.3f}", ha="center", fontsize=6.8)
        ax.text(index + width / 2, test_value + 0.004, f"{test_value:.3f}", ha="center", fontsize=6.8)
    fig.tight_layout()
    _save(fig, "fig_multiclass_models.png")


def plot_roc_pr() -> None:
    frame = _read_results("test_predictions_binary.csv")
    y_true = frame["seizure"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for name in MODEL_ORDER:
        scores = frame[f"score_{name}"].to_numpy()
        curves = roc_curve(y_true, scores)
        fpr, tpr, _ = curves
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        axes[0].plot(fpr, tpr, linewidth=1.1, color=MODEL_COLORS[name], label=f"{name.replace('_', ' ')} (AUC {roc_auc:.3f})")
        axes[1].plot(recall, precision, linewidth=1.1, color=MODEL_COLORS[name], label=f"{name.replace('_', ' ')} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", linewidth=0.7, color="#9A9A9A")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("(a) ROC", loc="left")
    axes[1].axhline(y_true.mean(), linestyle="--", linewidth=0.7, color="#9A9A9A")
    axes[1].set_xlabel("Recall (sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision–recall", loc="left")
    axes[0].legend(frameon=False, fontsize=6.8, loc="lower right")
    axes[1].legend(frameon=False, fontsize=6.8, loc="lower left")
    fig.tight_layout()
    _save(fig, "fig_roc_pr.png")


def _confusion_from_file(path, class_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path)
    frame = frame.set_index(frame.columns[0])
    frame.index = class_names
    frame.columns = [f"Pred {name}" for name in class_names]
    row_normalized = frame.div(frame.sum(axis=1), axis=0)
    annotations = frame.astype(int).astype(str) + "\n(" + (row_normalized * 100).round(1).astype(str) + "%)"
    return row_normalized, annotations


def plot_confusion_binary() -> None:
    selected = _read_json("selected_binary_model.json")
    row_normalized, annotations = _confusion_from_file(
        RESULTS / "confusion_binary_selected.csv",
        ["Non-seizure", "Seizure"],
    )
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    sns.heatmap(
        row_normalized,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(selected["model_display"], loc="left", fontsize=9)
    ax.tick_params(axis="both", labelsize=7.5)
    fig.tight_layout()
    _save(fig, "fig_confusion_binary.png")


def plot_confusion_multiclass() -> None:
    selected = _read_json("selected_multiclass_model.json")
    names = [f"{label} · {CLASS_SHORT[label]}" for label in range(1, 6)]
    row_normalized, annotations = _confusion_from_file(
        RESULTS / "confusion_multiclass_selected.csv",
        names,
    )
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    sns.heatmap(
        row_normalized,
        annot=annotations,
        fmt="",
        cmap="YlOrBr",
        cbar=False,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(selected["model_display"], loc="left", fontsize=9)
    ax.tick_params(axis="both", labelsize=7)
    fig.tight_layout()
    _save(fig, "fig_confusion_multiclass.png")


def plot_feature_ablation() -> None:
    table = _read_results("feature_ablation_binary.csv")
    order = ["time", "frequency", "wavelet", "combined"]
    table["feature_set"] = pd.Categorical(table["feature_set"], categories=order, ordered=True)
    table = table.sort_values("feature_set")
    x = np.arange(len(table))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar(
        x - width / 2,
        table["cv_f1_positive_mean"],
        width=width,
        yerr=table["cv_f1_positive_std"],
        capsize=3,
        color="#9BC7D6",
        edgecolor="white",
        label="Grouped 5-fold CV F1",
    )
    ax.bar(
        x + width / 2,
        table["test_f1_positive"],
        width=width,
        color="#0072B2",
        edgecolor="white",
        label="Held-out test F1",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{row.feature_set} ({row.n_features})" for row in table.itertuples()],
        rotation=0,
    )
    ax.set_ylabel("F1 score (seizure class)")
    ax.set_ylim(0.85, 1.0)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )
    for index, row in enumerate(table.itertuples()):
        cv_value = row.cv_f1_positive_mean
        cv_std = row.cv_f1_positive_std
        test_value = row.test_f1_positive
        ax.text(index - width / 2, cv_value + cv_std + 0.004, f"{cv_value:.3f}", ha="center", fontsize=6.8)
        ax.text(index + width / 2, test_value + 0.004, f"{test_value:.3f}", ha="center", fontsize=6.8)
    fig.tight_layout()
    _save(fig, "fig_feature_ablation.png")


def plot_importance() -> None:
    table = _read_results("permutation_importance_binary.csv").head(15).copy()
    table["group"] = table["feature"].map(_group_of)
    table["pretty"] = table["feature"].map(_pretty)
    group_colors = {"time": "#0072B2", "frequency": "#009E73", "wavelet": "#E69F00"}
    table = table.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh(
        table["pretty"],
        table["importance_mean"],
        xerr=table["importance_std"],
        color=[group_colors[group] for group in table["group"]],
        height=0.7,
        edgecolor="white",
    )
    ax.set_xlabel("Permutation importance (drop in F1)")
    ax.tick_params(axis="y", labelsize=7.5)
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=color, markersize=7, label=group) for group, color in group_colors.items()]
    ax.legend(handles=handles, frameon=False, title="Feature family", loc="lower right", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_permutation_importance.png")


def plot_feature_importance_simple() -> None:
    """Compatibility alias used by older scripts."""
    plot_importance()


def plot_leakage() -> None:
    table = _read_results("leakage_audit.csv")
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    tasks = ["binary", "multiclass"]
    splits = ["recording_group", "random_segment"]
    labels = {"recording_group": "Recording-group split", "random_segment": "Random segment split"}
    colors = {"recording_group": "#0072B2", "random_segment": "#D55E00"}
    width = 0.33
    positions = np.arange(len(tasks))
    for shift, split in [(-width / 2, splits[0]), (width / 2, splits[1])]:
        values = []
        for task in tasks:
            row = table[(table["task"] == task) & (table["split"] == split)].iloc[0]
            values.append(row["test_f1_positive"] if task == "binary" else row["test_f1_macro"])
        bars = ax.bar(
            positions + shift,
            values,
            width=width,
            color=colors[split],
            edgecolor="white",
            label=labels[split],
        )
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(["Binary (F1, seizure)", "Five-class (macro-F1)"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Held-out test score")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=7.2,
    )
    fig.tight_layout()
    _save(fig, "fig_leakage_audit.png")


def plot_error_examples(dataset) -> None:
    frame = _read_results("best_test_predictions_binary.csv")
    false_negative = frame[frame["error_type"] == "false_negative"].sort_values("score").head(2)
    false_positive = frame[frame["error_type"] == "false_positive"].sort_values("score", ascending=False).head(2)
    examples = pd.concat([false_negative, false_positive], ignore_index=True)
    if examples.empty:
        return
    signals = dataset.signals
    ids = dataset.meta["segment_id"].astype(str).tolist()
    index_by_id = {segment_id: index for index, segment_id in enumerate(ids)}
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 3.8), sharex=True)
    time = np.arange(signals.shape[1]) / FS
    for example, ax in zip(examples.itertuples(), axes.ravel()):
        signal = signals[index_by_id[example.segment_id]]
        color = "#D55E00" if example.seizure == 1 else "#0072B2"
        ax.plot(time, signal, color=color, linewidth=0.7)
        true_label = "Seizure" if example.seizure == 1 else "Non-seizure"
        predicted_label = "Seizure" if example.prediction == 1 else "Non-seizure"
        prefix = "FN" if example.error_type == "false_negative" else "FP"
        ax.set_title(
            f"{prefix}: true {true_label}, pred {predicted_label}",
            loc="left",
            fontsize=7.4,
        )
        ax.set_ylabel("a.u.", fontsize=7)
        ax.tick_params(axis="both", labelsize=7)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.8)
    _save(fig, "fig_error_examples.png")


def main() -> None:
    ensure_directories()
    if not (RESULTS / "selected_binary_model.json").exists():
        raise FileNotFoundError(
            "No experiment results found. Run `python -m src.experiments` first."
        )
    dataset = load_dataset()
    plot_pipeline()
    plot_class_distribution(dataset)
    plot_example_waveforms(dataset)
    plot_psd(dataset)
    plot_feature_distributions(dataset)
    plot_binary_models()
    plot_multiclass_models()
    plot_roc_pr()
    plot_confusion_binary()
    plot_confusion_multiclass()
    plot_feature_ablation()
    plot_importance()
    plot_leakage()
    plot_error_examples(dataset)
    print("All figures written to", FIGURES)


if __name__ == "__main__":
    main()
