"""Small hand-checked cases for the metric functions. Run: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as m  # noqa: E402


def test_risk_coverage_perfect_ranking():
    score = np.array([0.9, 0.8, 0.3, 0.1])
    correct = np.array([1, 1, 0, 0])
    cov, risk = m.risk_coverage_curve(score, correct)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(risk, [0, 0, 1 / 3, 0.5])
    assert np.isclose(m.aurc(score, correct), m.oracle_aurc(correct))


def test_aurc_worse_for_reversed_ranking():
    correct = np.array([1, 1, 0, 0])
    good = np.array([0.9, 0.8, 0.3, 0.1])
    assert m.aurc(-good, correct) > m.aurc(good, correct)


def test_threshold_for_target_risk():
    score = np.array([0.95, 0.9, 0.85, 0.6, 0.5])
    correct = np.array([1, 1, 1, 0, 1])
    thr = m.threshold_for_target_risk(score, correct, 0.0)
    assert thr == 0.85
    cov, risk = m.apply_threshold(score, correct, thr)
    assert cov == 0.6 and risk == 0.0


def test_auroc_and_fpr():
    pos = np.array([0.9, 0.8, 0.7])
    neg = np.array([0.1, 0.2, 0.75])
    assert np.isclose(m.auroc(pos, neg), 8 / 9)
    assert np.isclose(m.auroc(np.array([1.0]), np.array([1.0])), 0.5)
    assert m.fpr_at_tpr(pos, neg, 1.0) == 1 / 3


def test_ece_zero_when_calibrated():
    conf = np.array([1.0, 1.0, 0.5, 0.5])
    correct = np.array([1, 1, 1, 0])
    assert np.isclose(m.ece(conf, correct), 0.0)


def test_softmax_temperature():
    logits = np.array([[2.0, 0.0]])
    assert m.softmax(logits, 10.0)[0, 0] < m.softmax(logits, 1.0)[0, 0]
