"""Shared metrics and thresholds, so all three models are evaluated identically.

y_true: 0/1 labels (1 = default). y_prob: predicted probability of default.
A client is flagged as risky if y_prob >= threshold.
"""

import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(y_true, y_prob, threshold):
    """All metrics of the report for one set of predictions and one threshold.

    Threshold-free: roc_auc, pr_auc, brier, log_loss.
    At the threshold: accuracy, precision, recall, specificity, f1 and the confusion-matrix counts tp, fp, tn, fn.
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, y_pred),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def cv_summary(fold_results):
    """Mean and standard deviation over the CV folds, for the results table of the report.

    fold_results: one dict per fold, e.g. [evaluate(...) for each fold].
    Returns one row per metric with the columns mean, sd and "mean ± sd" (as text, 4 decimals).
    """
    folds = pd.DataFrame(fold_results)
    summary = pd.DataFrame({"mean": folds.mean(), "sd": folds.std(ddof=1)})
    summary["mean ± sd"] = summary["mean"].map("{:.4f}".format) + " ± " + summary["sd"].map("{:.4f}".format)
    return summary


def expected_cost(y_true, y_prob, threshold, cost_ratio):
    """Cost(threshold) = cost_ratio * FN + FP, i.e. a missed default costs cost_ratio times a wrong rejection."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = y_prob >= threshold
    false_negatives = np.sum((y_true == 1) & ~y_pred)
    false_positives = np.sum((y_true == 0) & y_pred)
    return cost_ratio * false_negatives + false_positives


def cost_threshold(y_true, y_prob, cost_ratio):
    """The threshold with the lowest expected cost on the given predictions.

    Use validation or out-of-fold predictions, never the test set. Every distinct predicted
    probability is tried as a threshold (computed in one pass with cumulative sums).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    order = np.argsort(-y_prob)
    prob, label = y_prob[order], y_true[order]
    flagged_defaults = np.cumsum(label)          # true positives when flagging the k riskiest
    flagged_repayers = np.cumsum(1 - label)      # false positives
    cost = cost_ratio * (label.sum() - flagged_defaults) + flagged_repayers
    last_of_value = np.r_[prob[1:] != prob[:-1], True]  # a threshold flags all clients with equal probability
    cost = np.where(last_of_value, cost, np.inf)
    best = int(np.argmin(cost))
    if cost_ratio * label.sum() <= cost[best]:  # flagging nobody is cheaper
        return float(np.nextafter(prob[0], np.inf))
    return float(prob[best])


def bayes_threshold(cost_ratio):
    """The threshold 1 / (1 + cost_ratio) from course notebook 03; optimal if the probabilities are calibrated."""
    return 1 / (1 + cost_ratio)


def rejection_rate_threshold(y_prob, rate=0.10):
    """The threshold that flags the riskiest `rate` share of the clients (e.g. the riskiest 10%)."""
    return float(np.quantile(np.asarray(y_prob), 1 - rate))


@contextmanager
def timer(results, key):
    """Measure runtime: `with timer(times, "fit_seconds"): model.fit(X, y)` stores the seconds in times[key]."""
    start = time.perf_counter()
    yield
    results[key] = time.perf_counter() - start
