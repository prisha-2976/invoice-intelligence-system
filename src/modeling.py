"""Shared preprocessing / evaluation helpers for both models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler

CATEGORICAL = ["vendor_number"]


def make_preprocessor(features: list[str], encoding: str = "ordinal", scale: bool = False):
    """Impute numerics (median), encode vendor, optionally scale.

    ``encoding="ordinal"`` suits tree models; ``"onehot"`` suits linear models.
    Unseen vendors at inference are handled safely in both cases.
    """
    numeric = [f for f in features if f not in CATEGORICAL]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale == "quantile":
        # Bounded scaling: extreme invoices (huge dollars, tiny quantities) cannot push a linear
        # model far outside the range it saw in training, which is what blows up a log-target Ridge.
        num_steps.append(("scale", QuantileTransformer(
            n_quantiles=200, output_distribution="normal", random_state=42)))
    elif scale:
        num_steps.append(("scale", StandardScaler()))

    if encoding == "onehot":
        cat_encoder = OneHotEncoder(handle_unknown="ignore")
    else:
        cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", cat_encoder, [c for c in features if c in CATEGORICAL]),
    ])


def full_pipeline(features, model, encoding="ordinal", scale=False) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(features, encoding, scale)), ("model", model)])


class VendorRatioBaseline(BaseEstimator, RegressorMixin):
    """Business-rule baseline: freight = vendor's median (freight / invoice dollars) x invoice dollars.

    No learned coefficients, so it cannot extrapolate wildly. Unseen vendors fall back to the
    overall median ratio. Any ML model has to beat this to be worth deploying.
    """

    def fit(self, X, y):
        dollars = pd.Series(np.asarray(X["invoice_dollars"], dtype=float)).replace(0, np.nan)
        ratio = pd.Series(np.asarray(y, dtype=float)) / dollars
        frame = pd.DataFrame({"vendor": np.asarray(X["vendor_number"]).astype(str), "ratio": ratio})
        self.vendor_ratio_ = frame.groupby("vendor")["ratio"].median().dropna().to_dict()
        self.global_ratio_ = float(frame["ratio"].median())
        return self

    def predict(self, X):
        vendors = pd.Series(np.asarray(X["vendor_number"]).astype(str))
        ratio = vendors.map(self.vendor_ratio_).fillna(self.global_ratio_).to_numpy()
        return ratio * np.asarray(X["invoice_dollars"], dtype=float)
