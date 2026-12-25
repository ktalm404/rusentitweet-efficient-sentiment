import numpy as np

from src.calibration import fit_macro_f1_bias, predict_with_bias


def test_bias_predictions_have_expected_shape():
    log_proba = np.log(np.array([[.80, .20], [.58, .42], [.35, .65], [.51, .49]]))
    labels = np.array([0, 1, 1, 0])
    bias, score = fit_macro_f1_bias(log_proba, labels)
    assert bias.shape == (2,)
    assert 0 <= score <= 1
    assert predict_with_bias(log_proba, bias).shape == labels.shape
