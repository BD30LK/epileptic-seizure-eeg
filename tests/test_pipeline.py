"""Fast structural tests for the data and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_FEATURES, FREQ_FEATURES, TIME_FEATURES, WAVELET_FEATURES
from src.data import load_dataset, reconstruct_recording_groups
from src.features import extract_features
from src.modeling import make_group_cv_folds, make_group_split, make_random_split


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(verify_hash=True)


def test_dataset_structure(dataset):
    assert dataset.signals.shape == (11_500, 178)
    assert dataset.meta["recording_group"].nunique() == 500
    assert dataset.meta.groupby("recording_group").size().eq(23).all()
    assert dataset.meta.groupby("recording_group")["label"].nunique().max() == 1
    assert dataset.meta["label"].value_counts().sort_index().to_dict() == {
        1: 2300,
        2: 2300,
        3: 2300,
        4: 2300,
        5: 2300,
    }
    assert dataset.meta["recording_group"].nunique() == 500
    assert dataset.meta.groupby("label")["recording_group"].nunique().eq(100).all()


def test_group_reconstruction_handles_missing_token():
    groups, segments = reconstruct_recording_groups(
        pd.Series(["X1.V1.791", "X2.V14"])
    )
    assert groups.tolist() == ["R791", "MISS_V14"]
    assert segments.tolist() == ["X1", "X2"]


def test_feature_groups_are_disjoint_and_complete():
    groups = TIME_FEATURES + FREQ_FEATURES + WAVELET_FEATURES
    assert len(groups) == len(set(groups))
    assert groups == ALL_FEATURES


def test_feature_extraction_small(dataset):
    features = extract_features(dataset.signals[:20])
    assert features.shape == (20, len(ALL_FEATURES))
    assert list(features.columns) == ALL_FEATURES
    assert np.isfinite(features.to_numpy()).all()


def test_group_split_has_no_recording_leakage(dataset):
    split = make_group_split(dataset.meta)
    assert split.train_mask.sum() == 9200
    assert split.test_mask.sum() == 2300
    assert not (split.train_mask & split.test_mask).any()
    assert split.segment_overlap_fraction(dataset.meta) == 0.0
    assert dataset.meta.loc[split.test_mask, "recording_group"].nunique() == 100
    assert dataset.meta.loc[split.test_mask].groupby("label")["recording_group"].nunique().eq(20).all()


def test_random_split_shows_expected_leakage(dataset):
    split = make_random_split(dataset.meta)
    assert split.train_mask.sum() == 9200
    assert split.test_mask.sum() == 2300
    assert split.segment_overlap_fraction(dataset.meta) > 0.9


def test_grouped_cv_folds(dataset):
    split = make_group_split(dataset.meta)
    train_meta = dataset.meta.loc[split.train_mask].reset_index(drop=True)
    folds = make_group_cv_folds(
        train_meta, dataset.meta.loc[split.train_mask, "label"].to_numpy()
    )
    assert len(folds) == 5
    for train_index, valid_index in folds:
        train_groups = set(train_meta.iloc[train_index]["recording_group"])
        valid_groups = set(train_meta.iloc[valid_index]["recording_group"])
        assert not train_groups & valid_groups
        assert len(valid_groups) == 80
