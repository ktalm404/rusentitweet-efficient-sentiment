"""Validation-only class-bias calibration for macro-F1."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def predict_with_bias(log_proba: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Return argmax predictions after applying an additive per-class bias."""
    return np.argmax(log_proba + bias.reshape(1, -1), axis=1)


def fit_macro_f1_bias(
    log_proba: np.ndarray,
    y_true: np.ndarray,
    n_rounds: int = 4,
    grid: tuple[float, ...] = (-0.60, -0.30, -0.15, 0.0, 0.15, 0.30, 0.60),
) -> tuple[np.ndarray, float]:
    """Greedily choose class offsets on a held-out validation set.

    Offsets are coordinate-searched from zero.  The procedure does not inspect any
    test labels and is deterministic, making it suitable for an educational benchmark.
    """
    if log_proba.ndim != 2 or len(log_proba) != len(y_true):
        raise ValueError("log_proba must be [n_examples, n_classes] and align with y_true")
    y_true = np.asarray(y_true)
    bias = np.zeros(log_proba.shape[1], dtype=float)
    best = f1_score(y_true, predict_with_bias(log_proba, bias), average="macro", zero_division=0)
    for _ in range(n_rounds):
        changed = False
        for cls in range(len(bias)):
            candidate_bias, candidate_score = bias.copy(), best
            for delta in grid:
                trial = bias.copy()
                trial[cls] += delta
                score = f1_score(y_true, predict_with_bias(log_proba, trial), average="macro", zero_division=0)
                if score > candidate_score + 1e-12:
                    candidate_bias, candidate_score = trial, score
            if candidate_score > best + 1e-12:
                bias, best, changed = candidate_bias, candidate_score, True
        if not changed:
            break
    return bias, float(best)
