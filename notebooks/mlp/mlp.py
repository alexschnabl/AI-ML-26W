"""The code that all MLP notebooks share.

The notebooks import it after adding the project folder to the path.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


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
