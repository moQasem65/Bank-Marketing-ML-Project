"""Reusable preprocessing pieces for the Bank Marketing project.

Kept in a module (not the notebook) so that the joblib artifacts in
saved_models/ can be unpickled from any other script, e.g. the Streamlit app.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def unknown_to_nan(X):
    """Map the literal 'unknown' category to NaN so it can be imputed."""
    Xc = X.copy()
    for c in Xc.columns:
        if Xc[c].dtype == object:
            Xc[c] = Xc[c].replace('unknown', np.nan)
    return Xc


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to [lower, upper] quantiles learned on the fit data.

    Fitted inside the pipeline, so the bounds come only from the training fold.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        Xd = pd.DataFrame(X)
        self.columns_ = list(Xd.columns)
        self.lo_ = Xd.quantile(self.lower).to_numpy()
        self.hi_ = Xd.quantile(self.upper).to_numpy()
        return self

    def transform(self, X):
        Xd = np.asarray(X, dtype=float)
        return np.clip(Xd, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.columns_, dtype=object)
