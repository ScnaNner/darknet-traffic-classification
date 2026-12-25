"""Unified evaluation metrics, bootstrap CIs, and statistical significance tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, and optional AUCs."""
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if y_proba is not None and y_proba.shape[1] == len(classes):
        try:
            y_bin = label_binarize(y_true, classes=np.arange(len(classes)))
            out["roc_auc_macro"] = float(
                roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
            )
            out["pr_auc_macro"] = float(average_precision_score(y_bin, y_proba, average="macro"))
        except ValueError:
            out["roc_auc_macro"] = float("nan")
            out["pr_auc_macro"] = float("nan")
    else:
        out["roc_auc_macro"] = float("nan")
        out["pr_auc_macro"] = float("nan")

    return out


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile bootstrap confidence intervals for Accuracy and Macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs[b] = accuracy_score(yt, yp)
        f1s[b] = f1_score(yt, yp, average="macro", zero_division=0)

    return {
        "accuracy_ci95": (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))),
        "macro_f1_ci95": (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))),
    }


def nadeau_bengio_paired_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_folds: int = 10,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """WEKA PairedCorrectedTTester (Nadeau & Bengio 2003) for k-fold cross-validation.

    Tests H0: mean(scores_a) == mean(scores_b) using variance correction (1/k + n_test/n_train).
    """
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    k = len(diff)
    assert k == n_folds, f"Expected {n_folds} fold scores, got {k}"

    mean_diff = float(np.mean(diff))
    var_diff = float(np.var(diff, ddof=1))
    corr_factor = (1.0 / k) + (1.0 / (k - 1.0))
    se_corr = np.sqrt(max(corr_factor * var_diff, 1e-18))

    if var_diff < 1e-16 and abs(mean_diff) < 1e-16:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = mean_diff / se_corr
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))

    if p_val < alpha:
        sig = "v" if mean_diff > 0 else "*"
    else:
        sig = "-"

    return {
        "mean_diff": mean_diff,
        "t_stat_corrected": float(t_stat),
        "p_value_corrected": p_val,
        "weka_sig_symbol": sig,
    }


def wilcoxon_paired_test(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test across fold scores."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    _, p_val = stats.wilcoxon(scores_a, scores_b, zero_method="wilcox")
    return float(p_val)
