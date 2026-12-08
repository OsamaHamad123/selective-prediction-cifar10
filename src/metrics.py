"""Metrics for selective prediction, calibration and out-of-distribution detection.

All functions take plain NumPy arrays so they can be tested without a model.
"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def reliability_bins(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, confs, counts = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        centers.append((lo + hi) / 2)
        counts.append(int(mask.sum()))
        accs.append(float(correct[mask].mean()) if mask.any() else np.nan)
        confs.append(float(confidence[mask].mean()) if mask.any() else np.nan)
    return np.array(centers), np.array(accs), np.array(confs), np.array(counts)


def risk_coverage_curve(score: np.ndarray, correct: np.ndarray):
    """Sort by score (high = keep first). Returns coverage and selective risk
    after keeping the top-k samples, for k = 1..n."""
    order = np.argsort(-score, kind="stable")
    errors = 1.0 - correct[order].astype(float)
    k = np.arange(1, len(score) + 1)
    coverage = k / len(score)
    risk = np.cumsum(errors) / k
    return coverage, risk


def aurc(score: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage_curve(score, correct)
    return float(risk.mean())


def oracle_aurc(correct: np.ndarray) -> float:
    """AURC of a perfect ranking that puts every correct prediction first."""
    return aurc(correct.astype(float), correct)


def risk_at_coverage(score: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    cov, risk = risk_coverage_curve(score, correct)
    idx = max(int(np.ceil(coverage * len(score))) - 1, 0)
    return float(risk[idx])


def threshold_for_target_risk(score: np.ndarray, correct: np.ndarray, target_risk: float) -> float:
    """Lowest threshold whose selective risk on this set is <= target_risk.
    Chosen on a validation set and then applied, unchanged, to the test set."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    errors = 1.0 - correct[order].astype(float)
    risk = np.cumsum(errors) / np.arange(1, len(s) + 1)
    ok = np.where(risk <= target_risk)[0]
    if len(ok) == 0:
        return float("inf")
    return float(s[ok.max()])


def apply_threshold(score: np.ndarray, correct: np.ndarray, threshold: float):
    keep = score >= threshold
    coverage = float(keep.mean())
    risk = float(1.0 - correct[keep].mean()) if keep.any() else float("nan")
    return coverage, risk


def auroc(pos_score: np.ndarray, neg_score: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative
    (ties count half). Positives = in-distribution."""
    scores = np.concatenate([pos_score, neg_score])
    ranks = _average_ranks(scores)
    n_pos, n_neg = len(pos_score), len(neg_score)
    r_pos = ranks[:n_pos].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fpr_at_tpr(pos_score: np.ndarray, neg_score: np.ndarray, tpr: float = 0.95) -> float:
    """Share of OOD samples accepted when the threshold keeps `tpr` of in-distribution samples."""
    thr = np.quantile(pos_score, 1.0 - tpr)
    return float((neg_score >= thr).mean())


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for fn(*arrays) over resampled rows."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(fn(*(a[idx] for a in arrays)))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
