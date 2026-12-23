"""Tests for multi-label metrics, threshold optimization, and class weighting."""
from __future__ import annotations

import numpy as np
import torch

from src.evaluation.metrics import compute_per_class_metrics, optimize_thresholds_on_validation
from src.training.trainer import compute_capped_pos_weights, compute_macro_roc_auc


def _toy(n: int = 400, c: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < np.array([0.5, 0.2, 0.05])).astype(np.float32)
    p = np.clip(y * 0.6 + rng.random((n, c)) * 0.5, 0.0, 1.0)
    return y, p


def test_perfect_predictions() -> None:
    y = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=float)
    df, cms = compute_per_class_metrics(y, y.copy(), ["a", "b"])
    df_idx = df.set_index("disease")
    assert df_idx.loc["MACRO_AVG", "roc_auc"] == 1.0
    assert df_idx.loc["MACRO_AVG", "f1"] == 1.0
    assert df_idx.loc["a", "sensitivity"] == 1.0
    assert df_idx.loc["a", "specificity"] == 1.0
    assert cms["a"]["tp"] == 2 and cms["a"]["tn"] == 2


def test_metrics_table_shape() -> None:
    y, p = _toy()
    df, _ = compute_per_class_metrics(y, p, ["a", "b", "c"])
    assert list(df["disease"]) == ["a", "b", "c", "MACRO_AVG"]
    for col in ("roc_auc", "pr_auc", "precision", "recall", "sensitivity", "specificity", "f1"):
        assert col in df.columns


def test_optimized_thresholds_improve_f1() -> None:
    y, p = _toy()
    thr_f1 = optimize_thresholds_on_validation(y, p, method="f1")
    default_df, _ = compute_per_class_metrics(y, p, ["a", "b", "c"], thresholds=0.5)
    tuned_df, _ = compute_per_class_metrics(y, p, ["a", "b", "c"], thresholds=thr_f1)
    assert tuned_df.set_index("disease").loc["MACRO_AVG", "f1"] >= (
        default_df.set_index("disease").loc["MACRO_AVG", "f1"] - 1e-9
    )
    assert np.all((thr_f1 > 0.0) & (thr_f1 <= 1.0))
    assert optimize_thresholds_on_validation(y, p, method="youden").shape == (3,)


def test_single_class_column_is_nan_safe() -> None:
    y = np.zeros((10, 2), dtype=np.float32)
    y[:5, 0] = 1.0
    p = np.random.default_rng(0).random((10, 2))
    df, _ = compute_per_class_metrics(y, p, ["a", "b"])
    assert np.isnan(df.set_index("disease").loc["b", "roc_auc"])
    assert not np.isnan(compute_macro_roc_auc(y, p))


def test_capped_pos_weights() -> None:
    labels = np.array([[1, 0], [0, 0], [0, 0], [0, 1], [0, 0], [0, 0]], dtype=np.float32)
    w = compute_capped_pos_weights(labels, cap=4.0)
    assert torch.allclose(w, torch.tensor([4.0, 4.0]))
