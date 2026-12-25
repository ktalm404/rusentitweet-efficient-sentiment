"""Small plotting and serialization helpers for experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, labels: Iterable[str], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=list(labels), xticks_rotation=32,
        normalize="true", values_format=".2f", cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def top_error_rows(frame, y_true, y_pred, confidence, n: int = 12):
    result = frame.copy()
    result["gold"] = y_true
    result["prediction"] = y_pred
    result["confidence"] = np.asarray(confidence)
    wrong = result[result["gold"] != result["prediction"]]
    return wrong.sort_values("confidence", ascending=False).head(n)
