"""Run the main experiments and write all numerical results.

Pipeline stages
---------------
1. Recording-level 80/20 split and grouped 5-fold CV on the training split.
2. Binary seizure-vs-non-seizure model comparison.
3. Five-class extension using the binary-selected hyperparameters.
4. Feature-family ablation, recording-level aggregation, bootstrap CIs.
5. Recording-leakage audit (random segment split vs recording-group split).
6. Permutation importance and preprocessing ablation.

Run from the repository root::

    python -m src.experiments
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_validate

from .config import (
    ALL_FEATURES,
    DATA_PROCESSED,
    DATA_RAW,
    FEATURE_GROUPS,
    FIGURES,
    N_JOBS,
    RANDOM_SEED,
    RESULTS,
    SEIZURE_LABEL,
    TEST_SIZE,
    ensure_directories,
)
from .data import load_dataset, save_summary, sha256_file, summarize_dataset
from .features import extract_features
from .modeling import (
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    binary_metrics,
    bootstrap_test_metrics,
    cv_scoring,
    fit_with_params,
    get_binary_scores,
    make_estimator,
    make_group_cv_folds,
    make_group_split,
    make_random_split,
    multiclass_metrics,
    parameter_grid,
    recording_level_metrics,
    tune_binary,
)


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def _load_features(dataset, use_bandpass: bool = True) -> pd.DataFrame:
    name = "bandpass" if use_bandpass else "unfiltered"
    path = DATA_PROCESSED / f"features_{name}.csv"
    expected = dataset.meta["segment_id"].to_numpy()
    if path.exists():
        frame = pd.read_csv(path)
        if frame["segment_id"].astype(str).to_numpy().tolist() != expected.tolist():
            raise ValueError(f"Cached feature table {path} does not match the dataset.")
        return frame
    _log(f"Extracting features ({name}); this can take ~40 s ...")
    features = extract_features(dataset.signals, use_bandpass=use_bandpass)
    features.insert(0, "segment_id", expected)
    features.to_csv(path, index=False)
    return features


def _common_version_info() -> dict[str, str]:
    import matplotlib
    import scipy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "random_seed": str(RANDOM_SEED),
        "n_jobs": str(N_JOBS),
    }


def _save_test_wide(
    test_meta: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    path: Path,
) -> None:
    frame = test_meta[["segment_id", "recording_group", "label", "seizure"]].reset_index(drop=True).copy()
    for name, values in predictions.items():
        frame[f"pred_{name}"] = values
    for name, values in scores.items():
        frame[f"score_{name}"] = values
    _write_csv(frame, path)


def _binary_models(
    X: np.ndarray,
    meta: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = meta["seizure"].to_numpy(dtype=int)
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    test_meta = meta.loc[test_mask].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    searches: dict[str, Any] = {}
    for name in MODEL_NAMES:
        _log(f"Tuning binary {name} ...")
        search, summary = tune_binary(name, X_train, y_train, folds)
        searches[name] = search
        estimator = search.best_estimator_
        y_pred = estimator.predict(X_test)
        y_score = get_binary_scores(estimator, X_test)
        predictions[name] = y_pred
        scores[name] = y_score
        metrics = binary_metrics(y_test, y_pred, y_score)
        recording_metrics, _ = recording_level_metrics(test_meta, y_pred, "binary")
        row = {
            "model": name,
            "model_display": MODEL_DISPLAY_NAMES[name],
            "best_params": json.dumps(search.best_params_),
            "n_combinations": summary["n_combinations"],
            "cv_f1_positive_mean": summary["cv_f1_positive_mean"],
            "cv_f1_positive_std": summary["cv_f1_positive_std"],
            **{f"test_{key}": value for key, value in metrics.items()},
            **{f"recording_{key}": value for key, value in recording_metrics.items()},
        }
        rows.append(row)
        _log(
            f"  {name}: CV F1={summary['cv_f1_positive_mean']:.4f}; "
            f"test F1={metrics['f1_positive']:.4f}; "
            f"test ROC-AUC={metrics['roc_auc']:.4f}"
        )
    comparison = pd.DataFrame(rows).sort_values(
        "cv_f1_positive_mean", ascending=False
    ).reset_index(drop=True)
    _write_csv(comparison, RESULTS / "model_comparison_binary.csv")
    _save_test_wide(
        test_meta, predictions, scores, RESULTS / "test_predictions_binary.csv"
    )

    best_name = str(comparison.loc[0, "model"])
    best_search = searches[best_name]
    best_estimator = best_search.best_estimator_
    best_row = comparison.loc[comparison["model"] == best_name].iloc[0].to_dict()
    y_pred_best = predictions[best_name]
    y_score_best = scores[best_name]

    confusion = pd.DataFrame(
        [[int(best_row["test_tn"]), int(best_row["test_fp"])],
         [int(best_row["test_fn"]), int(best_row["test_tp"])]],
        index=["True non-seizure", "True seizure"],
        columns=["Pred non-seizure", "Pred seizure"],
    )
    _write_csv(confusion.reset_index().rename(columns={"index": "actual"}), RESULTS / "confusion_binary_selected.csv")

    selected = {
        "task": "binary",
        "model": best_name,
        "model_display": MODEL_DISPLAY_NAMES[best_name],
        "best_params": best_search.best_params_,
        "cv_f1_positive_mean": float(best_row["cv_f1_positive_mean"]),
        "cv_f1_positive_std": float(best_row["cv_f1_positive_std"]),
        "n_train_groups": int(meta.loc[train_mask, "recording_group"].nunique()),
        "n_test_groups": int(test_meta["recording_group"].nunique()),
        "n_train_segments": int(train_mask.sum()),
        "n_test_segments": int(test_mask.sum()),
    }
    _write_json(selected, RESULTS / "selected_binary_model.json")

    best_frame = test_meta.copy()
    best_frame["prediction"] = y_pred_best
    best_frame["score"] = y_score_best
    best_frame["error_type"] = np.where(
        (best_frame["seizure"] == 0) & (best_frame["prediction"] == 1),
        "false_positive",
        np.where(
            (best_frame["seizure"] == 1) & (best_frame["prediction"] == 0),
            "false_negative",
            "correct",
        ),
    )
    _write_csv(best_frame, RESULTS / "best_test_predictions_binary.csv")

    ci = bootstrap_test_metrics(
        test_meta, y_pred_best, "binary", y_score=y_score_best
    )
    ci_rows = [
        {"task": "binary", "metric": metric, "lower": lower, "upper": upper}
        for metric, (lower, upper) in ci.items()
    ]
    _write_csv(pd.DataFrame(ci_rows), RESULTS / "bootstrap_ci_binary.csv")

    return comparison, {
        "selected": selected,
        "best_estimator": best_estimator,
        "best_params": best_search.best_params_,
        "searches": searches,
        "predictions": predictions,
        "scores": scores,
        "test_meta": test_meta,
        "best_prediction": y_pred_best,
        "best_score": y_score_best,
        "best_frame": best_frame,
    }


def _multiclass_models(
    X: np.ndarray,
    meta: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    binary_selected: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = meta["label"].to_numpy(dtype=int)
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    test_meta = meta.loc[test_mask].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    per_class_frames: list[pd.DataFrame] = []
    best_params_by_model = {
        row["model"]: row["best_params"] for row in binary_selected
    }
    for name in MODEL_NAMES:
        params = best_params_by_model[name]
        if isinstance(params, str):
            params = json.loads(params)
        _log(f"Evaluating multiclass {name} with binary-selected hyperparameters ...")
        estimator = fit_with_params(name, params)
        cv = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=folds,
            scoring=cv_scoring("multiclass"),
            n_jobs=N_JOBS,
            error_score="raise",
        )
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        predictions[name] = y_pred
        metrics, per_class = multiclass_metrics(y_test, y_pred)
        per_class.insert(0, "model", name)
        per_class_frames.append(per_class)
        recording_metrics, _ = recording_level_metrics(test_meta, y_pred, "multiclass")
        row = {
            "model": name,
            "model_display": MODEL_DISPLAY_NAMES[name],
            "best_params": json.dumps(params),
            "cv_accuracy_mean": float(cv["test_accuracy"].mean()),
            "cv_accuracy_std": float(cv["test_accuracy"].std()),
            "cv_balanced_accuracy_mean": float(cv["test_balanced_accuracy"].mean()),
            "cv_balanced_accuracy_std": float(cv["test_balanced_accuracy"].std()),
            "cv_f1_macro_mean": float(cv["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(cv["test_f1_macro"].std()),
            "cv_f1_weighted_mean": float(cv["test_f1_weighted"].mean()),
            "cv_f1_weighted_std": float(cv["test_f1_weighted"].std()),
            **{f"test_{key}": value for key, value in metrics.items()},
            **{f"recording_{key}": value for key, value in recording_metrics.items()},
        }
        rows.append(row)
        _log(
            f"  {name}: CV macro-F1={cv['test_f1_macro'].mean():.4f}; "
            f"test macro-F1={metrics['f1_macro']:.4f}; "
            f"test accuracy={metrics['accuracy']:.4f}"
        )
    comparison = pd.DataFrame(rows).sort_values(
        "cv_f1_macro_mean", ascending=False
    ).reset_index(drop=True)
    _write_csv(comparison, RESULTS / "model_comparison_multiclass.csv")
    _save_test_wide(test_meta, predictions, scores, RESULTS / "test_predictions_multiclass.csv")
    _write_csv(pd.concat(per_class_frames, ignore_index=True), RESULTS / "per_class_metrics_multiclass.csv")

    best_name = str(comparison.loc[0, "model"])
    best_params = json.loads(comparison.loc[0, "best_params"])
    best_estimator = fit_with_params(best_name, best_params)
    best_estimator.fit(X_train, y_train)
    y_pred_best = best_estimator.predict(X_test)
    best_row = comparison.loc[comparison["model"] == best_name].iloc[0].to_dict()
    matrix = confusion_matrix(y_test, y_pred_best, labels=[1, 2, 3, 4, 5])
    confusion = pd.DataFrame(
        matrix,
        index=[f"True {label}" for label in [1, 2, 3, 4, 5]],
        columns=[f"Pred {label}" for label in [1, 2, 3, 4, 5]],
    )
    _write_csv(confusion.reset_index().rename(columns={"index": "actual"}), RESULTS / "confusion_multiclass_selected.csv")
    selected = {
        "task": "multiclass",
        "model": best_name,
        "model_display": MODEL_DISPLAY_NAMES[best_name],
        "best_params": best_params,
        "cv_f1_macro_mean": float(best_row["cv_f1_macro_mean"]),
        "cv_f1_macro_std": float(best_row["cv_f1_macro_std"]),
        "n_train_groups": int(meta.loc[train_mask, "recording_group"].nunique()),
        "n_test_groups": int(test_meta["recording_group"].nunique()),
        "hyperparameter_note": (
            "Hyperparameters were selected on the binary task and reused for the "
            "five-class extension; no separate five-class search was performed."
        ),
    }
    _write_json(selected, RESULTS / "selected_multiclass_model.json")
    selected_frame = test_meta.copy()
    selected_frame["prediction"] = y_pred_best
    _write_csv(selected_frame, RESULTS / "best_test_predictions_multiclass.csv")
    ci = bootstrap_test_metrics(test_meta, y_pred_best, "multiclass")
    ci_rows = [
        {"task": "multiclass", "metric": metric, "lower": lower, "upper": upper}
        for metric, (lower, upper) in ci.items()
    ]
    _write_csv(pd.DataFrame(ci_rows), RESULTS / "bootstrap_ci_multiclass.csv")
    return comparison, {
        "selected": selected,
        "best_estimator": best_estimator,
        "best_params": best_params,
        "predictions": predictions,
        "test_meta": test_meta,
        "best_prediction": y_pred_best,
        "best_frame": selected_frame,
    }


def _feature_ablation(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    selected: dict[str, Any],
    params: dict[str, Any],
) -> pd.DataFrame:
    y = meta["seizure"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for group_name, columns in FEATURE_GROUPS.items():
        _log(f"Feature ablation: {group_name} ({len(columns)} features) ...")
        X = features[columns].to_numpy()
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        estimator = fit_with_params(selected["model"], params)
        cv = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=folds,
            scoring=cv_scoring("binary"),
            n_jobs=N_JOBS,
            error_score="raise",
        )
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        y_score = get_binary_scores(estimator, X_test)
        metrics = binary_metrics(y_test, y_pred, y_score)
        rows.append(
            {
                "feature_set": group_name,
                "n_features": len(columns),
                "model": selected["model"],
                "cv_f1_positive_mean": float(cv["test_f1_positive"].mean()),
                "cv_f1_positive_std": float(cv["test_f1_positive"].std()),
                "cv_f1_macro_mean": float(cv["test_f1_macro"].mean()),
                "cv_f1_macro_std": float(cv["test_f1_macro"].std()),
                **{f"test_{key}": value for key, value in metrics.items()},
            }
        )
        _log(
            f"  {group_name}: CV F1={cv['test_f1_positive'].mean():.4f}; "
            f"test F1={metrics['f1_positive']:.4f}"
        )
    table = pd.DataFrame(rows)
    _write_csv(table, RESULTS / "feature_ablation_binary.csv")
    return table


def _leakage_audit(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    group_split,
    random_split,
    selected_binary: dict[str, Any],
    selected_multiclass: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    X = features[ALL_FEATURES].to_numpy()
    rows: list[dict[str, Any]] = []
    for task, selected in [
        ("binary", selected_binary),
        ("multiclass", selected_multiclass),
    ]:
        y = (
            meta["seizure"].to_numpy(dtype=int)
            if task == "binary"
            else meta["label"].to_numpy(dtype=int)
        )
        for split_name, split in [
            ("recording_group", group_split),
            ("random_segment", random_split),
        ]:
            _log(f"Leakage audit: {task} / {split_name} ...")
            estimator = fit_with_params(selected["model"], selected["best_params"])
            estimator.fit(X[split.train_mask], y[split.train_mask])
            y_pred = estimator.predict(X[split.test_mask])
            test_meta = meta.loc[split.test_mask].reset_index(drop=True)
            if task == "binary":
                y_score = get_binary_scores(estimator, X[split.test_mask])
                metrics = binary_metrics(y[split.test_mask], y_pred, y_score)
                f1_value = metrics["f1_positive"]
            else:
                metrics, _ = multiclass_metrics(y[split.test_mask], y_pred)
                f1_value = metrics["f1_macro"]
            rows.append(
                {
                    "task": task,
                    "split": split_name,
                    "model": selected["model"],
                    "test_accuracy": metrics["accuracy"],
                    "test_f1_macro": metrics["f1_macro"],
                    "test_f1_positive": f1_value if task == "binary" else np.nan,
                    "test_roc_auc": metrics.get("roc_auc", np.nan) if task == "binary" else np.nan,
                    "n_test_segments": int(split.test_mask.sum()),
                    "n_test_recordings": int(test_meta["recording_group"].nunique()),
                    "overlap_of_test_recordings_with_train": split.overlap(meta),
                    "fraction_test_segments_from_seen_recordings": split.segment_overlap_fraction(meta),
                }
            )
    table = pd.DataFrame(rows)
    _write_csv(table, RESULTS / "leakage_audit.csv")
    return table


def _permutation_importance(
    best_estimator: Any,
    features: pd.DataFrame,
    meta: pd.DataFrame,
    test_mask: np.ndarray,
) -> pd.DataFrame:
    _log("Computing permutation importance ...")
    X_test = features[ALL_FEATURES].to_numpy()[test_mask]
    y_test = meta["seizure"].to_numpy(dtype=int)[test_mask]
    result = permutation_importance(
        best_estimator,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_SEED,
        n_jobs=N_JOBS,
    )
    table = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    _write_csv(table, RESULTS / "permutation_importance_binary.csv")
    return table


def _preprocessing_ablation(
    dataset,
    meta: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    selected: dict[str, Any],
    params: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for label, use_bandpass in [("bandpass_0.5_40Hz", True), ("unfiltered_dc_removed", False)]:
        features = _load_features(dataset, use_bandpass=use_bandpass)
        X = features[ALL_FEATURES].to_numpy()
        y = meta["seizure"].to_numpy(dtype=int)
        estimator = fit_with_params(selected["model"], params)
        cv = cross_validate(
            estimator,
            X[train_mask],
            y[train_mask],
            cv=folds,
            scoring=cv_scoring("binary"),
            n_jobs=N_JOBS,
            error_score="raise",
        )
        estimator.fit(X[train_mask], y[train_mask])
        y_pred = estimator.predict(X[test_mask])
        y_score = get_binary_scores(estimator, X[test_mask])
        metrics = binary_metrics(y[test_mask], y_pred, y_score)
        rows.append(
            {
                "preprocessing": label,
                "cv_f1_positive_mean": float(cv["test_f1_positive"].mean()),
                "cv_f1_positive_std": float(cv["test_f1_positive"].std()),
                **{f"test_{key}": value for key, value in metrics.items()},
            }
        )
    table = pd.DataFrame(rows)
    _write_csv(table, RESULTS / "preprocessing_ablation.csv")
    return table


def main() -> None:
    started = time.time()
    ensure_directories()
    dataset = load_dataset()
    meta = dataset.meta.reset_index(drop=True)
    features_bandpass = _load_features(dataset, use_bandpass=True)

    csv_hash = sha256_file(DATA_RAW / "Epileptic Seizure Recognition.csv")
    summary = summarize_dataset(dataset, csv_hash=csv_hash)
    save_summary(summary, RESULTS / "data_audit.json")
    _write_json(_common_version_info(), RESULTS / "software_versions.json")

    group_split = make_group_split(meta)
    random_split = make_random_split(meta)
    train_mask, test_mask = group_split.train_mask, group_split.test_mask
    meta_train = meta.loc[train_mask].reset_index(drop=True)
    y5 = meta["label"].to_numpy(dtype=int)
    folds = make_group_cv_folds(meta_train, y5[train_mask])

    split_table = meta.copy()
    split_table["split"] = np.where(test_mask, "test", "train")
    split_table["cv_fold"] = np.nan
    fold_assignments = np.full(train_mask.sum(), -1, dtype=int)
    for fold_index, (_, valid_index) in enumerate(folds, start=1):
        fold_assignments[valid_index] = fold_index
    split_table.loc[train_mask, "cv_fold"] = fold_assignments
    _write_csv(split_table, RESULTS / "splits.csv")

    X = features_bandpass[ALL_FEATURES].to_numpy()
    binary_comparison, binary_bundle = _binary_models(
        X, meta, train_mask, test_mask, folds
    )
    binary_selected = binary_bundle["selected"]
    _log(
        f"Selected binary model: {binary_selected['model_display']} "
        f"(CV F1={binary_selected['cv_f1_positive_mean']:.4f})"
    )

    multiclass_comparison, multiclass_bundle = _multiclass_models(
        X,
        meta,
        train_mask,
        test_mask,
        folds,
        comparison_to_list(binary_comparison),
    )
    multiclass_selected = multiclass_bundle["selected"]
    _log(
        f"Selected multiclass model: {multiclass_selected['model_display']} "
        f"(CV macro-F1={multiclass_selected['cv_f1_macro_mean']:.4f})"
    )

    _feature_ablation(
        features_bandpass,
        meta,
        train_mask,
        test_mask,
        folds,
        binary_selected,
        binary_bundle["best_params"],
    )
    _leakage_audit(
        features_bandpass,
        meta,
        group_split,
        random_split,
        binary_selected,
        multiclass_selected,
        folds,
    )
    _permutation_importance(
        binary_bundle["best_estimator"],
        features_bandpass,
        meta,
        test_mask,
    )
    _preprocessing_ablation(
        dataset,
        meta,
        train_mask,
        test_mask,
        folds,
        binary_selected,
        binary_bundle["best_params"],
    )

    elapsed = time.time() - started
    _write_json(
        {
            "elapsed_seconds": round(elapsed, 1),
            "binary_selected": binary_selected,
            "multiclass_selected": multiclass_selected,
            "n_features": len(ALL_FEATURES),
            "feature_groups": {k: len(v) for k, v in FEATURE_GROUPS.items()},
        },
        RESULTS / "run_summary.json",
    )
    _log(f"Experiments finished in {elapsed:.1f} s")


def comparison_to_list(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.to_dict(orient="records")


if __name__ == "__main__":
    main()
