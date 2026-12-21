import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Only features available immediately after checkout.
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
    "estimated_total_mins",
]

TARGET_COL = "is_late"

# Single source of truth for the warning cutoff (used by train, predict and app).
DEFAULT_THRESHOLD = 0.25

# Continuous/numeric features
NUMERIC_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "estimated_total_mins",
]

# Binary flags treated as categorical features
CATEGORICAL_FEATURES = [
    "is_rainy",
    "is_peak_hour",
]


def add_domain_features(df):
    """Create features using only checkout-available information."""
    out = df.copy()

    out["estimated_total_mins"] = (
        out["estimated_prep_mins"] + 2 * out["distance_km"]
    )

    return out


def build_pipeline(classifier=None):
    """Build a complete preprocessing and classification pipeline."""

    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", classifier),
        ]
    )
