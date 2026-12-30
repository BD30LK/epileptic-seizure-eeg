"""Group-aware splits, classifiers, cross-validation and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CV_FOLDS, N_JOBS, RANDOM_SEED, TEST_SIZE

MODEL_NAMES = ("logistic", "svm", "random_forest", "hist_gradient_boosting")
MODEL_DISPLAY_NAMES = {
    "logistic": "Logistic regression",
    "svm": "SVM (RBF)",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Hist. gradient boosting",
}


@dataclass(frozen=True)
class DataSplit:
    """A pair of disjoint segment-index masks."""

    train_mask: np.ndarray
    test_mask: np.ndarray
    train_groups: np.ndarray
    test_groups: np.ndarray

    def overlap(self, meta: pd.DataFrame) -> float:
        train_groups = set(self.train_groups.tolist())
        test_groups = set(self.test_groups.tolist())
        if not test_groups:
            return 0.0
        shared = train_groups.intersection(test_groups)
        return len(shared) / len(test_groups)

    def segment_overlap_fraction(self, meta: pd.DataFrame) -> float:
        """Fraction of test segments whose recording also occurs in training."""
        shared = set(self.train_groups.tolist()).intersection(self.test_groups.tolist())
        if not shared:
            return 0.0
        return float(meta.loc[self.test_mask, "recording_group"].isin(shared).mean())


def make_group_split(
    meta: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> DataSplit:
    """Stratified hold-out split at the recording-group level."""
    group_labels = (
        meta.groupby("recording_group", sort=True)["label"]
        .first()
        .reset_index()
    )
    train_groups, test_groups = train_test_split(
        group_labels["recording_group"].to_numpy(),
        test_size=test_size,
        stratify=group_labels["label"].to_numpy(),
        random_state=seed,
    )
    train_mask = meta["recording_group"].isin(train_groups).to_numpy()
    test_mask = meta["recording_group"].isin(test_groups).to_numpy()
    if (train_mask & test_mask).any():
        raise AssertionError("A recording appears in both train and test.")
    return DataSplit(
        train_mask=train_mask,
        test_mask=test_mask,
        train_groups=np.sort(train_groups),
        test_groups=np.sort(test_groups),
    )


def make_random_split(
    meta: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> DataSplit:
    """Ordinary stratified segment-level split used only for the leakage audit."""
    indices = np.arange(len(meta))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=meta["label"].to_numpy(),
        random_state=seed,
    )
    train_mask = np.zeros(len(meta), dtype=bool)
    test_mask = np.zeros(len(meta), dtype=bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    return DataSplit(
        train_mask=train_mask,
        test_mask=test_mask,
        train_groups=np.unique(meta.loc[train_mask, "recording_group"].to_numpy()),
        test_groups=np.unique(meta.loc[test_mask, "recording_group"].to_numpy()),
    )


def make_group_cv_folds(
    meta_train: pd.DataFrame,
    stratify_labels: np.ndarray,
    n_splits: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pre-compute grouped, stratified CV folds on a training subset.

    Stratification uses the five-class label even for the binary task so that
    each fold keeps the class composition of the original dataset.
    """
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    dummy = np.zeros((len(meta_train), 1))
    folds = list(
        splitter.split(
            dummy,
            stratify_labels,
            groups=meta_train["recording_group"].to_numpy(),
        )
    )
    for train_index, valid_index in folds:
        train_groups = set(meta_train.iloc[train_index]["recording_group"])
        valid_groups = set(meta_train.iloc[valid_index]["recording_group"])
        if train_groups & valid_groups:
            raise AssertionError("Group leakage inside a CV fold.")
    return folds


def make_estimator(name: str, seed: int = RANDOM_SEED) -> Pipeline:
    """Build an unfitted preprocessing + classifier pipeline."""
    if name == "logistic":
        classifier = LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=seed,
        )
    elif name == "svm":
        classifier = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            cache_size=2000,
            random_state=seed,
            probability=False,
        )
    elif name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=N_JOBS,
            random_state=seed,
        )
    elif name == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=300,
            max_leaf_nodes=31,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        )
    else:
        raise KeyError(f"Unknown model {name!r}.")
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", classifier),
        ]
    )


def parameter_grid(name: str) -> dict[str, list[Any]]:
    """Compact, computationally tractable hyperparameter grids."""
    if name == "logistic":
        return {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    if name == "svm":
        return {
            "clf__C": [0.1, 1.0, 10.0, 100.0],
            "clf__gamma": ["scale", 0.01, 0.1],
        }
    if name == "random_forest":
        return {"clf__max_features": ["sqrt", 0.3]}
    if name == "hist_gradient_boosting":
        return {
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_leaf_nodes": [15, 31],
        }
    raise KeyError(f"Unknown model {name!r}.")


def tuning_scorer(task: str):
    from sklearn.metrics import make_scorer

    if task == "binary":
        return make_scorer(f1_score, pos_label=1)
    if task == "multiclass":
        return make_scorer(f1_score, average="macro")
    raise KeyError(f"Unknown task {task!r}.")


def cv_scoring(task: str) -> dict[str, Any]:
    from sklearn.metrics import make_scorer

    if task == "binary":
        return {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_positive": make_scorer(f1_score, pos_label=1),
            "f1_macro": make_scorer(f1_score, average="macro"),
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        }
    if task == "multiclass":
        return {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": make_scorer(f1_score, average="macro"),
            "f1_weighted": make_scorer(f1_score, average="weighted"),
        }
    raise KeyError(f"Unknown task {task!r}.")


def tune_binary(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = RANDOM_SEED,
) -> tuple[GridSearchCV, dict[str, Any]]:
    """Tune one classifier on grouped folds and return the search + summary."""
    search = GridSearchCV(
        make_estimator(name, seed=seed),
        parameter_grid(name),
        scoring=tuning_scorer("binary"),
        cv=folds,
        n_jobs=N_JOBS,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    best = search.best_index_
    summary = {
        "model": name,
        "model_display": MODEL_DISPLAY_NAMES[name],
        "cv_f1_positive_mean": float(search.cv_results_["mean_test_score"][best]),
        "cv_f1_positive_std": float(search.cv_results_["std_test_score"][best]),
        "best_params": dict(search.best_params_),
        "n_combinations": int(len(search.cv_results_["params"])),
        "n_folds": int(len(folds)),
    }
    return search, summary


def fit_with_params(
    name: str,
    params: dict[str, Any],
    seed: int = RANDOM_SEED,
) -> Pipeline:
    estimator = make_estimator(name, seed=seed)
    estimator.set_params(**params)
    return estimator


def get_binary_scores(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Return a monotone seizure score for a fitted pipeline."""
    try:
        probabilities = estimator.predict_proba(X)
    except AttributeError:
        scores = estimator.decision_function(X)
        return np.asarray(scores).reshape(-1)
    classifier = estimator.named_steps["clf"] if hasattr(estimator, "named_steps") else estimator
    classes = np.asarray(classifier.classes_)
    positive_index = int(np.where(classes == 1)[0][0])
    return np.asarray(probabilities[:, positive_index])


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float | int]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    result: dict[str, float | int] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "sensitivity": float(true_positive / max(true_positive + false_negative, 1)),
        "specificity": float(true_negative / max(true_negative + false_positive, 1)),
        "tp": int(true_positive),
        "tn": int(true_negative),
        "fp": int(false_positive),
        "fn": int(false_negative),
    }
    if y_score is not None:
        result["roc_auc"] = float(roc_auc_score(y_true, y_score))
        result["average_precision"] = float(average_precision_score(y_true, y_score))
    return result


def multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[dict[str, float], pd.DataFrame]:
    labels = [1, 2, 3, 4, 5]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    per_class = pd.DataFrame(
        {
            "label": labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    return result, per_class


def recording_level_metrics(
    meta: pd.DataFrame,
    y_pred: np.ndarray,
    task: str,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Aggregate segment predictions to one prediction per held-out recording."""
    frame = meta[["recording_group", "label", "seizure"]].copy()
    frame["prediction"] = y_pred
    if task == "binary":
        grouped = frame.groupby("recording_group").agg(
            true=("seizure", "first"),
            vote=("prediction", "mean"),
        )
        grouped["prediction"] = (grouped["vote"] >= 0.5).astype(int)
        metrics = binary_metrics(
            grouped["true"].to_numpy(), grouped["prediction"].to_numpy()
        )
        metrics.pop("f1_macro", None)
        metrics.pop("f1_weighted", None)
        metrics["n_recordings"] = int(len(grouped))
        return metrics, grouped
    if task == "multiclass":
        grouped = frame.groupby("recording_group").agg(
            true=("label", "first"),
            prediction=("prediction", lambda values: values.value_counts().idxmax()),
        )
        y_true = grouped["true"].to_numpy()
        y_hat = grouped["prediction"].to_numpy()
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_hat)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_hat)),
            "f1_macro": float(f1_score(y_true, y_hat, average="macro", zero_division=0)),
            "n_recordings": int(len(grouped)),
        }
        return metrics, grouped
    raise KeyError(f"Unknown task {task!r}.")


def bootstrap_test_metrics(
    meta_test: pd.DataFrame,
    y_pred: np.ndarray,
    task: str,
    y_score: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, tuple[float, float]]:
    """Cluster bootstrap over held-out recordings.

    Segments from one recording are resampled together, preserving the
    within-recording correlation that makes naive segment-level intervals too
    narrow.
    """
    groups = meta_test["recording_group"].to_numpy()
    unique_groups = np.unique(groups)
    index_by_group = {group: np.where(groups == group)[0] for group in unique_groups}
    y_true = meta_test["seizure"].to_numpy() if task == "binary" else meta_test["label"].to_numpy()
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "accuracy": [],
        "f1_macro": [],
    }
    if task == "binary":
        values["f1_positive"] = []
        if y_score is not None:
            values["roc_auc"] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([index_by_group[group] for group in sampled])
        if task == "binary":
            y_hat = y_pred[indices]
            y_val = y_true[indices]
            values["accuracy"].append(float(accuracy_score(y_val, y_hat)))
            values["f1_macro"].append(
                float(f1_score(y_val, y_hat, average="macro", zero_division=0))
            )
            values["f1_positive"].append(
                float(f1_score(y_val, y_hat, pos_label=1, zero_division=0))
            )
            if y_score is not None:
                values["roc_auc"].append(float(roc_auc_score(y_val, y_score[indices])))
        else:
            y_hat = y_pred[indices]
            y_val = y_true[indices]
            values["accuracy"].append(float(accuracy_score(y_val, y_hat)))
            values["f1_macro"].append(
                float(f1_score(y_val, y_hat, average="macro", zero_division=0))
            )
    return {
        key: (float(np.percentile(value_list, 2.5)), float(np.percentile(value_list, 97.5)))
        for key, value_list in values.items()
    }
