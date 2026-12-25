"""Check that archived test metrics match the distributed per-tweet predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_metrics_are_reproducible_from_predictions():
    data = pd.read_csv(RESULTS / "test_predictions.csv")
    stats = json.loads((RESULTS / "comparison.json").read_text())
    assert len(data) == 2679 and data.id.is_unique
    assert not data.isna().any().any()
    for column, metrics in stats["test"].items():
        assert set(data[column]) <= set(stats["labels"])
        assert round(accuracy_score(data.gold, data[column]), 4) == metrics["accuracy"]
        for average in ("macro", "weighted"):
            f1 = f1_score(data.gold, data[column], average=average)
            assert round(f1, 4) == metrics[f"{average}_f1"]
    expected_vote = np.where(data.tiny == data.transfer, data.tiny, data.adapt)
    np.testing.assert_array_equal(data.vote, expected_vote)
