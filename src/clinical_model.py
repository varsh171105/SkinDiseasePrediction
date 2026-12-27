"""Workflow, clinical branch: Clinical Data Preprocessing -> Random Forest -> clinical feature vector.

A finding is 1 (yes), 0 (no) or missing (not known). The training records are complete, but
people rarely know every answer, so the forest is also trained on copies with answers hidden.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

HIDDEN_COPIES = 5


def columns(profile):
    return C.NUMERIC + C.CATEGORICAL + C.PROFILES[profile]["binary"]


def answers(X):
    """The columns somebody fills in. Derived ones follow from them."""
    return [c for c in X.columns if c not in C.DERIVED]


def derive(X):
    """Fill the derived columns. They stay missing when the answers do not settle them."""
    def either(a, b):
        return np.where((a == 1) | (b == 1), 1.0, np.where(a.isna() | b.isna(), np.nan, 0.0))
    X = X.copy()
    X["elderly_patient"] = (X["age"] >= 60).astype(float).where(X["age"].notna())
    X["lesion_change"] = either(X["new_lesion"], X["worsening"])
    X["pigmented_no_keratosis"] = 1 - either(1 - X["pigmentation"], X["keratosis"])
    return X


def hide(X, known):
    """Copy of X in which answers are missing wherever `known` (rows x answers) is False."""
    X, cols = X.copy(), answers(X)
    numbers = [c for c in cols if c not in C.CATEGORICAL]
    X[numbers] = X[numbers].astype(float)
    X[cols] = X[cols].where(pd.DataFrame(known, index=X.index, columns=cols), np.nan)
    return derive(X)


def known_share(X):
    """Share of the form that is filled in, per row."""
    return X[answers(X)].notna().mean(axis=1).to_numpy()


class PartialFormForest:
    def __init__(self, profile):
        prep = ColumnTransformer([
            # Missing age -> median (plus a 'was missing' indicator), then normalise.
            ("age", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), C.NUMERIC),
            # Missing gender / lesion_evolution become their own category.
            ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                       OneHotEncoder(handle_unknown="ignore")), C.CATEGORICAL),
            # The forest handles missing findings itself.
            ("binary", "passthrough", C.PROFILES[profile]["binary"]),
        ])
        self.model = make_pipeline(prep, RandomForestClassifier(
            n_estimators=400, min_samples_leaf=8, max_features="sqrt",
            class_weight="balanced_subsample", random_state=C.SEED, n_jobs=2))

    def fit(self, X, y):
        rng = np.random.default_rng(C.SEED)
        shape = (len(X), len(answers(X)))
        copies = [hide(X, np.ones(shape, bool))]
        for _ in range(HIDDEN_COPIES):         # each row keeps its own random share of answers
            copies.append(hide(X, rng.random(shape) < rng.random((len(X), 1))))
        self.model.fit(pd.concat(copies), np.tile(y, len(copies)))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(derive(X))


def build(profile="leak_free"):
    """Preprocessing is part of the model, so it is fitted on training folds only."""
    return PartialFormForest(profile)


def inputs(df, profile="leak_free"):
    return df[columns(profile)]
