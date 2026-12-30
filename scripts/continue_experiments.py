"""Continue the experiment run after the multiclass checkpoint.

This utility is intentionally small: the full pipeline in ``src.experiments``
is the canonical entry point.  It exists so an interrupted run can reuse the
already-computed binary and multiclass model comparisons.
"""

from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import ALL_FEATURES, FEATURE_GROUPS, RESULTS, ensure_directories
from src.data import load_dataset, sha256_file
from src.experiments import (
    _feature_ablation,
    _leakage_audit,
    _load_features,
    _log,
    _permutation_importance,
    _preprocessing_ablation,
)
from src.modeling import (
    MODEL_DISPLAY_NAMES,
    bootstrap_test_metrics,
    fit_with_params,
    make_group_cv_folds,
    make_group_split,
    make_random_split,
)


def _write_json(payload: dict, name: str) -> None:
    (RESULTS / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    started = time.time()
    ensure_directories()
    dataset = load_dataset()
    meta = dataset.meta.reset_index(drop=True)
    features = _load_features(dataset, use_bandpass=True)
    group_split = make_group_split(meta)
    random_split = make_random_split(meta)
    train_mask, test_mask = group_split.train_mask, group_split.test_mask
    meta_train = meta.loc[train_mask].reset_index(drop=True)
    folds = make_group_cv_folds(meta_train, meta.loc[train_mask, "label"].to_numpy())
    test_meta = meta.loc[test_mask].reset_index(drop=True)

    selected_binary = json.loads(
        (RESULTS / "selected_binary_model.json").read_text(encoding="utf-8")
    )
    binary_comparison = pd.read_csv(RESULTS / "model_comparison_binary.csv")
    multiclass_comparison = pd.read_csv(RESULTS / "model_comparison_multiclass.csv")
    test_multi = pd.read_csv(RESULTS / "test_predictions_multiclass.csv")

    best_multi = multiclass_comparison.sort_values(
        "cv_f1_macro_mean", ascending=False
    ).iloc[0]
    best_name = str(best_multi["model"])
    best_params = json.loads(best_multi["best_params"])
    y_test = meta.loc[test_mask, "label"].to_numpy(dtype=int)
    pred_column = f"pred_{best_name}"
    y_pred_best = test_multi[pred_column].to_numpy(dtype=int)
    if len(y_pred_best) != len(test_meta):
        raise AssertionError("Saved multiclass predictions do not match the test split.")
    _log(f"Resuming with multiclass selection: {best_name}")

    labels = [1, 2, 3, 4, 5]
    matrix = confusion_matrix(y_test, y_pred_best, labels=labels)
    confusion = pd.DataFrame(
        matrix,
        index=[f"True {label}" for label in labels],
        columns=[f"Pred {label}" for label in labels],
    )
    confusion.reset_index().rename(columns={"index": "actual"}).to_csv(
        RESULTS / "confusion_multiclass_selected.csv", index=False
    )
    selected_multiclass = {
        "task": "multiclass",
        "model": best_name,
        "model_display": MODEL_DISPLAY_NAMES[best_name],
        "best_params": best_params,
        "cv_f1_macro_mean": float(best_multi["cv_f1_macro_mean"]),
        "cv_f1_macro_std": float(best_multi["cv_f1_macro_std"]),
        "n_train_groups": int(meta.loc[train_mask, "recording_group"].nunique()),
        "n_test_groups": int(test_meta["recording_group"].nunique()),
        "hyperparameter_note": (
            "Hyperparameters were selected on the binary task and reused for the "
            "five-class extension; no separate five-class search was performed."
        ),
    }
    _write_json(selected_multiclass, "selected_multiclass_model.json")
    best_frame = test_meta.copy()
    best_frame["prediction"] = y_pred_best
    best_frame.to_csv(RESULTS / "best_test_predictions_multiclass.csv", index=False)
    ci = bootstrap_test_metrics(test_meta, y_pred_best, "multiclass")
    pd.DataFrame(
        [
            {"task": "multiclass", "metric": metric, "lower": lower, "upper": upper}
            for metric, (lower, upper) in ci.items()
        ]
    ).to_csv(RESULTS / "bootstrap_ci_multiclass.csv", index=False)

    binary_estimator = fit_with_params(
        selected_binary["model"], selected_binary["best_params"]
    )
    binary_estimator.fit(
        features[ALL_FEATURES].to_numpy()[train_mask],
        meta.loc[train_mask, "seizure"].to_numpy(dtype=int),
    )
    _feature_ablation(
        features,
        meta,
        train_mask,
        test_mask,
        folds,
        selected_binary,
        selected_binary["best_params"],
    )
    _leakage_audit(
        features,
        meta,
        group_split,
        random_split,
        selected_binary,
        selected_multiclass,
        folds,
    )
    _permutation_importance(binary_estimator, features, meta, test_mask)
    _preprocessing_ablation(
        dataset,
        meta,
        train_mask,
        test_mask,
        folds,
        selected_binary,
        selected_binary["best_params"],
    )
    _write_json(
        {
            "elapsed_seconds": round(time.time() - started, 1),
            "binary_selected": selected_binary,
            "multiclass_selected": selected_multiclass,
            "n_features": len(ALL_FEATURES),
            "feature_groups": {k: len(v) for k, v in FEATURE_GROUPS.items()},
        },
        "run_summary.json",
    )
    _log(f"Continuation finished in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
