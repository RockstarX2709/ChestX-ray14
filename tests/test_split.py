"""Tests for label encoding and patient-disjoint splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import COL_IMAGE, COL_LABELS, COL_PATIENT, LABELS, encode_labels
from src.data.splitting import assert_no_patient_overlap, patient_level_multilabel_split


def test_label_parsing() -> None:
    vec1 = encode_labels("Effusion|Mass")
    assert vec1[LABELS.index("Effusion")] == 1.0 and vec1[LABELS.index("Mass")] == 1.0
    assert vec1.sum() == 2.0

    vec2 = encode_labels("No Finding")
    assert vec2.sum() == 0.0

    vec3 = encode_labels("Hernia")
    assert vec3[LABELS.index("Hernia")] == 1.0 and vec3.sum() == 1.0


def test_patient_split_is_disjoint_and_complete(mini_pipeline_env) -> None:
    df = pd.read_csv(mini_pipeline_env["root"] / "processed" / "filtered_metadata.csv")
    train, val, test = patient_level_multilabel_split(df, 0.70, 0.15, 0.15, seed=0)
    sets = [set(d[COL_PATIENT]) for d in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(train) + len(val) + len(test) == len(df)


def test_leakage_detected() -> None:
    a = pd.DataFrame({COL_PATIENT: [1, 2]})
    b = pd.DataFrame({COL_PATIENT: [2, 3]})
    c = pd.DataFrame({COL_PATIENT: [4, 5]})
    with pytest.raises(AssertionError):
        assert_no_patient_overlap(a, b, c)


def test_split_is_deterministic(mini_pipeline_env) -> None:
    df = pd.read_csv(mini_pipeline_env["root"] / "processed" / "filtered_metadata.csv")
    a = patient_level_multilabel_split(df, seed=7)[2]
    b = patient_level_multilabel_split(df, seed=7)[2]
    assert np.array_equal(a[COL_IMAGE].values, b[COL_IMAGE].values)
