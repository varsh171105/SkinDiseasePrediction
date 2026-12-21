"""Workflow, clinical branch: Clinical Data Preprocessing -> Random Forest -> clinical feature vector."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def columns(profile):
    return C.NUMERIC + C.CATEGORICAL + C.PROFILES[profile]["binary"]


def build(profile="leak_free"):
    """Preprocessing is part of the pipeline, so it is fitted on training folds only."""
    prep = ColumnTransformer([
        # Missing values -> median (plus a 'was missing' indicator), then normalise.
        ("age", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), C.NUMERIC),
        # Missing gender / lesion_evolution become their own category.
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                   OneHotEncoder(handle_unknown="ignore")), C.CATEGORICAL),
        ("binary", "passthrough", C.PROFILES[profile]["binary"]),
    ])
    return make_pipeline(prep, RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced_subsample", random_state=C.SEED, n_jobs=2))


def inputs(df, profile="leak_free"):
    return df[columns(profile)]
