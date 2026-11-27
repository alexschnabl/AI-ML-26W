"""Shared figures, so the plots of all three models look the same in the report.

`results` maps a label to (y_true, y_prob), e.g. {"MLP": (y_test, p_mlp), "LR": (y_test, p_lr)}.
Every function returns the matplotlib Figure; save it with save() or log it with wandb.Image(fig).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from src.enums import Model, check

FIGURES = Path(__file__).resolve().parents[1] / "reports" / "figures"


def roc_curves(results, title="ROC curve"):
    """True positive rate against false positive rate for every threshold; AUC in the legend."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, (y_true, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{label} (AUC {roc_auc_score(y_true, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="random (AUC 0.500)")
    ax.set(xlabel="false positive rate", ylabel="true positive rate (recall)", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def pr_curves(results, title="Precision-recall curve"):
    """Precision against recall for every threshold; PR-AUC (average precision) in the legend.

    The dashed line is the default rate: the precision of flagging clients at random.
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, (y_true, y_prob) in results.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(recall, precision, label=f"{label} (PR-AUC {average_precision_score(y_true, y_prob):.3f})")
    default_rate = np.mean(next(iter(results.values()))[0])
    ax.axhline(default_rate, linestyle="--", color="grey", label=f"random ({default_rate:.3f})")
    ax.set(xlabel="recall", ylabel="precision", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def confusion_matrix_plot(y_true, y_prob, threshold, title="Confusion matrix"):
    """Counts and row shares of the four outcomes at one threshold (rows: truth, columns: prediction)."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    counts = confusion_matrix(y_true, y_pred, labels=[0, 1])
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if shares[i, j] > 0.5 else "black"
            ax.text(j, i, f"{counts[i, j]:,}\n({shares[i, j]:.1%})", ha="center", va="center", color=color)
    names = ["repaid (0)", "default (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="predicted", ylabel="actual", title=f"{title} (threshold {threshold:.3f})")
    fig.tight_layout()
    return fig


def save(fig, model, name):
    """Save a figure as reports/figures/<model>/<name>.png, e.g. save(fig, Model.MLP, "roc_curve")."""
    folder = FIGURES / check(Model, model)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path
