"""The code that all MLP notebooks share.

The notebooks import it after adding the project folder to the path.
"""

import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

from src.data import SEED, cv_folds
from src.enums import Model
from src.evaluation import cv_summary, evaluate, rejection_rate_threshold, timer
from src.tracking import init_run

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ["WANDB_SILENT"] = "true"  # no login details in the notebook output


# Preprocessing (01_preprocessing.ipynb)

def column_groups(X):
    """Sort the features of the base dataset by the preprocessing they need."""
    categorical = list(X.select_dtypes("category").columns)
    numbers = X.columns.drop(categorical)
    numeric_log = [c for c in numbers if c.startswith("AMT_") or c.endswith("_SOCIAL_CIRCLE")]
    binary = [c for c in numbers if c.startswith(("FLAG_", "REG_", "LIVE_")) or c == "NOT_EMPLOYED"]
    numeric = [c for c in numbers if c not in numeric_log + binary]
    return {"numeric_log": numeric_log, "numeric": numeric, "binary": binary, "categorical": categorical}


def make_preprocessing(X):
    """Return a new, unfitted pipeline that turns the features into the inputs of the network."""
    groups = column_groups(X)
    impute_log_standardize = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    impute_standardize = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    impute_one_hot = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(min_frequency=0.001, handle_unknown="infrequent_if_exist", sparse_output=False),
    )
    return ColumnTransformer([
        ("numeric_log", impute_log_standardize, groups["numeric_log"]),
        ("numeric", impute_standardize, groups["numeric"]),
        ("binary", "passthrough", groups["binary"]),
        ("categorical", impute_one_hot, groups["categorical"]),
        ("was_missing", MissingIndicator(error_on_new=False), list(X.columns)),
    ]).set_output(transform="pandas")


# Model and training (02_baseline.ipynb)

def make_model(n_features):
    """Return a new MLP with random weights. The output is a logit; the sigmoid turns it into a probability."""
    return nn.Sequential(
        nn.Linear(n_features, 128), nn.ReLU(),  # hidden layer 1
        nn.Linear(128, 64), nn.ReLU(),          # hidden layer 2
        nn.Linear(64, 1),                       # output layer
    )


def to_tensor(data):
    """Copy a table or column to the graphics card."""
    return torch.tensor(data.to_numpy(dtype="float32"), device=DEVICE)


def train_model(Z_train, y_train, Z_stop, y_stop, learning_rate, batch_size, patience, max_epochs=100):
    """Train a new model with early stopping. Return the best model and both losses per epoch."""
    features, target = to_tensor(Z_train), to_tensor(y_train)
    features_stop, target_stop = to_tensor(Z_stop), to_tensor(y_stop)

    torch.manual_seed(SEED)
    model = make_model(features.shape[1]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()  # sigmoid + cross-entropy loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history, best_loss = [], np.inf
    for epoch in range(1, max_epochs + 1):
        batch_losses = []
        for batch in torch.randperm(len(features), device=DEVICE).split(batch_size):  # shuffle, cut into batches
            optimizer.zero_grad()                       # set the gradients to zero
            output = model(features[batch]).squeeze(1)  # forward pass
            loss = criterion(output, target[batch])     # compute the loss
            loss.backward()                             # compute the gradients (backpropagation)
            optimizer.step()                            # update the parameters
            batch_losses.append(loss.item())

        with torch.no_grad():  # no gradients needed, nothing is learned here
            validation_loss = criterion(model(features_stop).squeeze(1), target_stop).item()
        history.append({"epoch": epoch, "training loss": np.mean(batch_losses), "validation loss": validation_loss})

        # early stopping
        if validation_loss < best_loss:
            best_loss, best_epoch, best_parameters = validation_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_parameters)
    return model, pd.DataFrame(history).set_index("epoch")


def predict(model, Z):
    """Return the predicted probability of default for every client."""
    with torch.no_grad():
        return torch.sigmoid(model(to_tensor(Z))).squeeze(1).cpu().numpy()


# Cross-validation

METRICS = ["roc_auc", "pr_auc", "log_loss", "brier", "accuracy", "precision", "recall", "f1", "best_epoch", "seconds"]


def run_fold(X, y, fit_rows, val_rows, **hyperparameters):
    """Preprocess and train on the training folds, then predict the validation fold."""
    y_fit = y.iloc[fit_rows]
    preprocessing = make_preprocessing(X)
    Z_fit = preprocessing.fit_transform(X.iloc[fit_rows])
    Z_val = preprocessing.transform(X.iloc[val_rows])

    Z_train, Z_stop, y_train, y_stop = train_test_split(Z_fit, y_fit, test_size=0.1, stratify=y_fit, random_state=SEED)
    model, history = train_model(Z_train, y_train, Z_stop, y_stop, **hyperparameters)
    return predict(model, Z_val), history


def cross_validate(X, y, **hyperparameters):
    """Run all five folds. Return one prediction per client, the metrics per fold and the losses per fold."""
    p_all = pd.Series(np.nan, index=y.index)
    results, histories = [], {}
    for fold, (fit_rows, val_rows) in enumerate(cv_folds().split(X, y), start=1):
        times = {}
        with timer(times, "seconds"):
            p_val, histories[fold] = run_fold(X, y, fit_rows, val_rows, **hyperparameters)
        p_all.iloc[val_rows] = p_val
        metrics = evaluate(y.iloc[val_rows], p_val, rejection_rate_threshold(p_val, 0.10))  # riskiest 10% flagged
        results.append({"fold": fold, **metrics, "best_epoch": histories[fold]["validation loss"].idxmin(), **times})
    return p_all, pd.DataFrame(results).set_index("fold")[METRICS], histories


def plot_losses(histories, title):
    """Training and validation loss per epoch for one or several folds; dots mark the best epochs."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, history in enumerate(histories.values()):
        for name, color in {"training loss": "C0", "validation loss": "C1"}.items():
            ax.plot(history.index, history[name], color=color, linewidth=1.5, label=name if i == 0 else None)
        best = history["validation loss"].idxmin()
        ax.plot(best, history.loc[best, "validation loss"], "o", color="C1", markersize=7, markeredgecolor="white",
                label="best epoch" if i == 0 else None)
    ax.set(xlabel="epoch", ylabel="cross-entropy loss", title=title)
    ax.legend(loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# Tracking

def track(dataset, what, hyperparameters, folds, histories, figures):
    """Log one cross-validation as the W&B run mlp-<dataset>-<what>."""
    run = init_run(Model.MLP, dataset, what, config=hyperparameters,
                   # no computer name, local paths or console output in the public project
                   settings=wandb.Settings(console="off", x_disable_meta=True, host="local"))

    # charts: mean loss of the five folds per epoch, up to the epoch where the first fold stopped
    run.define_metric("loss/*", step_metric="epoch")
    shortest = min(len(history) for history in histories.values())
    for epoch, losses in pd.concat(histories).groupby("epoch").mean().head(shortest).iterrows():
        run.log({"epoch": epoch,
                 "loss/training": losses["training loss"],
                 "loss/validation": losses["validation loss"]})

    # figures and the scores of every fold
    run.log({"folds": wandb.Table(dataframe=folds.reset_index()),
             **{name: wandb.Image(figure) for name, figure in figures.items()}})

    # final scores: columns in the table of all runs, no charts
    summary = cv_summary(folds)
    scores = {**summary["mean"], **summary["sd"].add_suffix("_sd")}
    for name in ["epoch", *scores]:
        run.define_metric(name, hidden=True)
    run.summary.update(scores)
    run.finish()
    return run
