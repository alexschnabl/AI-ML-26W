"""Load the prepared datasets, the shared train/test split and the shared CV folds."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.enums import Dataset, check

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SEED = 69


def load(dataset=Dataset.BASE):
    """Return (train, test) of the labeled clients, split by split.csv.

    dataset: Dataset.BASE (86 features, main table) or Dataset.EXTENDED (457 features, + the six additional tables).
    Both frames are indexed by SK_ID_CURR and contain TARGET.
    """
    dataset = check(Dataset, dataset)
    data = pd.read_parquet(PROCESSED / f"labeled_{dataset}.parquet")
    split = pd.read_csv(PROCESSED / "split.csv", index_col="SK_ID_CURR")["split"].reindex(data.index)
    return data[split == "train"], data[split == "test"]


def load_kaggle_test(dataset=Dataset.BASE):
    """Return the Kaggle test clients (no TARGET), cleaned the same way."""
    dataset = check(Dataset, dataset)
    return pd.read_parquet(PROCESSED / f"kaggle_test_{dataset}.parquet")


def features_and_target(df):
    """Split a frame into the feature matrix X and the target y."""
    return df.drop(columns="TARGET"), df["TARGET"]


def cv_folds():
    """The shared 5-fold stratified cross-validation inside train (same folds for every model)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
