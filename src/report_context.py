"""Load and expose the numerical results used by the PDF builders."""

from __future__ import annotations

import importlib.metadata as metadata
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RESULTS


def _read_json(name: str) -> dict[str, Any]:
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing result file {path}. Run `python -m src.experiments` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing result file {path}. Run `python -m src.experiments` first."
        )
    return pd.read_csv(path)


@dataclass(frozen=True)
class ReportContext:
    audit: dict[str, Any]
    binary: pd.DataFrame
    multiclass: pd.DataFrame
    ablation: pd.DataFrame
    leakage: pd.DataFrame
    preprocessing: pd.DataFrame
    importance: pd.DataFrame
    per_class: pd.DataFrame
    predictions_binary: pd.DataFrame
    selected_binary: dict[str, Any]
    selected_multiclass: dict[str, Any]
    bootstrap_binary: pd.DataFrame
    bootstrap_multiclass: pd.DataFrame
    software: dict[str, str]
    confusion_binary: pd.DataFrame
    confusion_multiclass: pd.DataFrame

    @property
    def binary_selected_row(self) -> pd.Series:
        return self.binary.loc[self.binary["model"] == self.selected_binary["model"]].iloc[0]

    @property
    def multiclass_selected_row(self) -> pd.Series:
        return self.multiclass.loc[
            self.multiclass["model"] == self.selected_multiclass["model"]
        ].iloc[0]

    @property
    def binary_best_test_row(self) -> pd.Series:
        return self.binary.sort_values("test_f1_positive", ascending=False).iloc[0]

    @property
    def multiclass_best_test_row(self) -> pd.Series:
        return self.multiclass.sort_values("test_f1_macro", ascending=False).iloc[0]

    def ci(self, task: str, metric: str) -> tuple[float, float] | None:
        frame = (
            self.bootstrap_binary if task == "binary" else self.bootstrap_multiclass
        )
        row = frame.loc[frame["metric"] == metric]
        if row.empty:
            return None
        return float(row.iloc[0]["lower"]), float(row.iloc[0]["upper"])

    def leakage_row(self, task: str, split: str) -> pd.Series:
        row = self.leakage.loc[
            (self.leakage["task"] == task) & (self.leakage["split"] == split)
        ]
        if row.empty:
            raise ValueError(f"No leakage row for task={task}, split={split}.")
        return row.iloc[0]


PACKAGE_NAMES = {
    "numpy": "NumPy",
    "pandas": "pandas",
    "scipy": "SciPy",
    "scikit-learn": "scikit-learn",
    "matplotlib": "Matplotlib",
    "pywavelets": "PyWavelets",
    "seaborn": "seaborn",
    "joblib": "joblib",
    "reportlab": "ReportLab",
}


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package, display in PACKAGE_NAMES.items():
        try:
            versions[display] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def load_context() -> ReportContext:
    audit = _read_json("data_audit.json")
    binary = _read_csv("model_comparison_binary.csv")
    multiclass = _read_csv("model_comparison_multiclass.csv")
    predictions_binary = _read_csv("test_predictions_binary.csv")
    selected_binary = _read_json("selected_binary_model.json")
    selected_multiclass = _read_json("selected_multiclass_model.json")
    bootstrap_binary = _read_csv("bootstrap_ci_binary.csv")
    bootstrap_multiclass = _read_csv("bootstrap_ci_multiclass.csv")
    software = _read_json("software_versions.json")
    confidence = _read_json("confidence_intervals.json") if (
        RESULTS / "confidence_intervals.json"
    ).exists() else {}
    confusion_binary = _read_csv("confusion_binary_selected.csv")
    confusion_multiclass = _read_csv("confusion_multiclass_selected.csv")
    return ReportContext(
        audit=audit,
        binary=binary,
        multiclass=multiclass,
        ablation=_read_csv("feature_ablation_binary.csv"),
        leakage=_read_csv("leakage_audit.csv"),
        preprocessing=_read_csv("preprocessing_ablation.csv"),
        importance=_read_csv("permutation_importance_binary.csv"),
        per_class=_read_csv("per_class_metrics_multiclass.csv"),
        predictions_binary=predictions_binary,
        selected_binary=selected_binary,
        selected_multiclass=selected_multiclass,
        bootstrap_binary=bootstrap_binary,
        bootstrap_multiclass=bootstrap_multiclass,
        software=software,
        confusion_binary=confusion_binary,
        confusion_multiclass=confusion_multiclass,
    )


def f3(value: Any) -> str:
    return f"{float(value):.3f}"


def f2(value: Any) -> str:
    return f"{float(value):.2f}"


def pct(value: Any, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def ci_phrase(context: ReportContext, task: str, metric: str) -> str:
    bounds = context.ci(task, metric)
    if bounds is None:
        return ""
    return f"95% CI {f3(bounds[0])}–{f3(bounds[1])}"
