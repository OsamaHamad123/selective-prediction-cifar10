"""Evaluate selective prediction, calibration and OOD detection from saved logits.

Everything that needs fitting (temperature, thresholds) is fitted on the 5,000-image
validation split and then applied unchanged to the test set.

Usage: python src/evaluate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

import metrics as m

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
TARGET_RISKS = [0.02, 0.05]
OOD_SHARE = 0.2  # mixed test: 10,000 CIFAR-10 + 2,500 SVHN images


def fit_temperature(logits, labels):
    res = minimize_scalar(lambda t: m.nll(m.softmax(logits, t), labels), bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def scores(logits, temperature, mc_probs):
    p = m.softmax(logits, temperature)
    return {
        "msp": p.max(1),  # maximum softmax probability
        "neg_entropy": (p * np.log(np.clip(p, 1e-12, 1))).sum(1),
        "mc_dropout_msp": mc_probs.max(1),
        "energy": temperature * logsumexp(logits / temperature, axis=1),  # higher = more in-distribution
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = np.load(OUT / "logits.npz")
    val_logits, val_y = d["val_logits"], d["val_labels"]
    test_logits, test_y = d["test_logits"], d["test_labels"]
    ood_logits = d["ood_logits"]

    T = fit_temperature(val_logits, val_y)
    val_pred, test_pred = val_logits.argmax(1), test_logits.argmax(1)
    val_ok, test_ok = (val_pred == val_y).astype(int), (test_pred == test_y).astype(int)

    report = {"temperature": T}

    # 1. Accuracy and calibration on the test set
    p1, pT = m.softmax(test_logits, 1.0), m.softmax(test_logits, T)
    report["test"] = {
        "n": int(len(test_y)),
        "accuracy": float(test_ok.mean()),
        "accuracy_95ci": m.bootstrap_ci(lambda c: c.mean(), test_ok),
        "nll_before": m.nll(p1, test_y),
        "nll_after_temperature": m.nll(pT, test_y),
        "ece_before": m.ece(p1.max(1), test_ok),
        "ece_after_temperature": m.ece(pT.max(1), test_ok),
    }

    # 2. Selective prediction: which score ranks errors last?
    s_val = scores(val_logits, T, d["val_mc_probs"])
    s_test = scores(test_logits, T, d["test_mc_probs"])
    sel = {}
    for name in ["msp", "neg_entropy", "mc_dropout_msp"]:
        row = {
            "aurc": m.aurc(s_test[name], test_ok),
            "aurc_95ci": m.bootstrap_ci(m.aurc, s_test[name], test_ok, n_boot=300),
            "risk_at_coverage": {str(c): m.risk_at_coverage(s_test[name], test_ok, c) for c in (0.5, 0.8, 0.9, 1.0)},
            "target_risk": {},
        }
        for r in TARGET_RISKS:
            thr = m.threshold_for_target_risk(s_val[name], val_ok, r)
            cov_v, risk_v = m.apply_threshold(s_val[name], val_ok, thr)
            cov_t, risk_t = m.apply_threshold(s_test[name], test_ok, thr)
            ci = m.bootstrap_ci(lambda s, c: m.apply_threshold(s, c, thr)[1], s_test[name], test_ok, n_boot=300)
            row["target_risk"][str(r)] = {
                "threshold_from_validation": thr,
                "validation": {"coverage": cov_v, "risk": risk_v},
                "test": {"coverage": cov_t, "risk": risk_t, "risk_95ci": ci},
            }
        sel[name] = row
    report["selective"] = sel
    report["oracle_aurc"] = m.oracle_aurc(test_ok)

    # 3. OOD detection: CIFAR-10 test (in-distribution) vs SVHN test (OOD)
    s_ood = scores(ood_logits, T, d["ood_mc_probs"])
    report["ood"] = {
        name: {"auroc": m.auroc(s_test[name], s_ood[name]), "fpr_at_95tpr": m.fpr_at_tpr(s_test[name], s_ood[name])}
        for name in ["msp", "neg_entropy", "mc_dropout_msp", "energy"]
    }

    # 4. Mixed stream: OOD images count as errors (no correct label exists).
    rng = np.random.default_rng(0)
    n_ood = int(len(test_y) * OOD_SHARE / (1 - OOD_SHARE))
    pick = rng.choice(len(ood_logits), n_ood, replace=False)
    mixed_ok = np.concatenate([test_ok, np.zeros(n_ood, int)])
    mixed = {}
    for name in ["msp", "energy"]:
        mixed_score = np.concatenate([s_test[name], s_ood[name][pick]])
        thr = m.threshold_for_target_risk(s_val[name], val_ok, 0.05)  # chosen without any OOD data
        cov, risk = m.apply_threshold(mixed_score, mixed_ok, thr)
        accepted_ood = float((s_ood[name][pick] >= thr).mean())
        mixed[name] = {"threshold_from_validation_5pct": thr, "coverage": cov, "risk": risk, "share_of_ood_accepted": accepted_ood,
                       "aurc": m.aurc(mixed_score, mixed_ok)}
    report["mixed_stream"] = {"n_in": int(len(test_y)), "n_ood": n_ood, "results": mixed}

    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    plots(test_ok, s_test, s_ood, p1, pT, T, mixed_ok, pick)
    print(json.dumps(report, indent=1))


def plots(test_ok, s_test, s_ood, p1, pT, T, mixed_ok, pick):
    # risk-coverage
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, label in [("msp", "max softmax"), ("neg_entropy", "entropy"), ("mc_dropout_msp", "MC dropout")]:
        cov, risk = m.risk_coverage_curve(s_test[name], test_ok)
        ax.plot(cov, risk, label=label)
    cov, risk = m.risk_coverage_curve(test_ok.astype(float), test_ok)
    ax.plot(cov, risk, "k:", label="oracle")
    ax.set_xlabel("coverage (share of images the model answers)")
    ax.set_ylabel("selective risk (error rate on answered images)")
    ax.set_title("Risk-coverage, CIFAR-10 test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "risk_coverage.png", dpi=150)
    plt.close(fig)

    # reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, p, title in [(axes[0], p1, "before (T = 1)"), (axes[1], pT, f"after temperature scaling (T = {T:.2f})")]:
        centers, accs, confs, counts = m.reliability_bins(p.max(1), test_ok)
        ax.bar(centers, np.nan_to_num(accs), width=1 / 15, edgecolor="k", alpha=0.7, label="accuracy")
        ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
        ax.set_title(title)
        ax.set_xlabel("confidence")
    axes[0].set_ylabel("accuracy")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png", dpi=150)
    plt.close(fig)

    # OOD score histograms
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, name, label in [(axes[0], "msp", "max softmax probability"), (axes[1], "energy", "energy score")]:
        ax.hist(s_test[name], bins=50, alpha=0.6, density=True, label="CIFAR-10 test")
        ax.hist(s_ood[name], bins=50, alpha=0.6, density=True, label="SVHN (OOD)")
        ax.set_xlabel(label)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "ood_histograms.png", dpi=150)
    plt.close(fig)

    # mixed stream risk-coverage
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, label in [("msp", "max softmax"), ("energy", "energy")]:
        sc = np.concatenate([s_test[name], s_ood[name][pick]])
        cov, risk = m.risk_coverage_curve(sc, mixed_ok)
        ax.plot(cov, risk, label=label)
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk (OOD counted as error)")
    ax.set_title("Risk-coverage, CIFAR-10 test + 20% SVHN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "risk_coverage_mixed.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
