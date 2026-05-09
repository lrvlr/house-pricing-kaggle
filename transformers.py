import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
import category_encoders as ce


class CatBoostCustom(BaseEstimator, TransformerMixin):
    """Applies CatBoostEncoder to a list of categorical columns in a pipeline."""

    def __init__(self, cat):
        self.cat = cat
        self.cbe = ce.CatBoostEncoder(cols=cat, handle_unknown="value")

    def fit(self, X, y):
        self.cbe.fit(X[self.cat], y)
        return self

    def transform(self, X, y=None):
        X[self.cat] = self.cbe.transform(X[self.cat])
        return X


class OneHotCustom(BaseEstimator, TransformerMixin):
    """Applies OneHotEncoder to a list of columns, dropping the originals."""

    def __init__(self, cat):
        self.cat = cat
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def fit(self, X, y):
        self.ohe.fit(X[self.cat], y)
        return self

    def transform(self, X, y=None):
        encoded = pd.DataFrame(self.ohe.transform(X[self.cat]))
        X = pd.concat([X.drop(columns=self.cat), encoded], axis=1)
        return X


class CustomImputer(BaseEstimator, TransformerMixin):
    """SimpleImputer that preserves DataFrame column names."""

    def __init__(self, strategy="mean", fill_value=-1):
        self.strategy = strategy
        self.fill_value = fill_value
        self.imp = SimpleImputer(strategy=self.strategy, fill_value=self.fill_value)

    def fit(self, X, y=None):
        self.imp.fit(X, y)
        return self

    def transform(self, X, y=None):
        colnames = X.columns
        X = pd.DataFrame(self.imp.transform(X))
        X.columns = colnames
        return X


class CustomScaler(BaseEstimator, TransformerMixin):
    """RobustScaler that preserves DataFrame column names."""

    def __init__(self, rng):
        self.rng = rng
        self.scaler = RobustScaler(quantile_range=self.rng)

    def fit(self, X, y=None):
        self.scaler.fit(X, y)
        return self

    def transform(self, X, y=None):
        colnames = X.columns
        X = pd.DataFrame(self.scaler.transform(X))
        X.columns = colnames
        return X


class CatBivariates(BaseEstimator, TransformerMixin):
    """
    Concatenates pairs of categorical columns into new bivariate features.

    features: dict mapping new_name -> (col1, col2)
    drop: if True and dismiss is empty, drops all source columns automatically
    """

    def __init__(self, features={}, drop=True, dismiss=[]):
        self.features = features
        self.drop = drop
        self.dismiss = dismiss

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        dropall = self.drop and len(self.dismiss) == 0
        for name, fts in self.features.items():
            X[name] = X[fts[0]].astype(str) + "-" + X[fts[1]].astype(str)
            if dropall:
                self.dismiss.extend([fts[0], fts[1]])
        X.drop(columns=self.dismiss, inplace=True)
        return X

    def getDismissed(self):
        return self.dismiss

    def getVars(self):
        return self.features


class NumBivariates(BaseEstimator, TransformerMixin):
    """
    Creates new numerical features from pairs of existing columns.

    method options:
      mulBiv  — multiply two columns
      sumBiv  — sum a list of columns
      difBiv  — subtract col2 from col1
      boolBiv — 1 if col > threshold, else 0
      binsBiv — pd.cut with given bin edges and labels
    """

    def __init__(self, features={}, drop=False, dismiss=[], method="mulBiv", asDummies=False):
        self.features = features
        self.drop = drop
        self.dismiss = dismiss
        self.method = method
        self.asDummies = asDummies

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        dropall = self.drop and len(self.dismiss) == 0
        for name, fts in self.features.items():
            X[name] = getattr(self, self.method)(X, fts)
            if self.asDummies:
                X = pd.get_dummies(X, columns=[name], drop_first=False)
            if dropall:
                self.dismiss.extend([fts[0], fts[1]])
        X.drop(columns=self.dismiss, inplace=True)
        return X

    def mulBiv(self, X, fts):
        return X[fts[0]] * X[fts[1]]

    def boolBiv(self, X, fts):
        return (X[fts[0]] > fts[1]).astype(int)

    def sumBiv(self, X, fts):
        return X[fts].sum(axis=1)

    def difBiv(self, X, fts):
        return X[fts[0]] - X[fts[1]]

    def binsBiv(self, X, fts):
        return pd.cut(X[fts[0]], bins=fts[1], labels=fts[2]).astype(int)

    def getDismissed(self):
        return self.dismiss

    def getVars(self):
        return self.features


class NumBivariatesBool(BaseEstimator, TransformerMixin):
    """
    Creates boolean (0/1) features: 1 if col > threshold, else 0.
    Kept separate from NumBivariates for backward compatibility.
    """

    def __init__(self, features={}, drop=False, dismiss=[]):
        self.features = features
        self.drop = drop
        self.dismiss = dismiss

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        dropall = self.drop and len(self.dismiss) == 0
        for name, fts in self.features.items():
            X[name] = (X[fts[0]] > fts[1]).astype(int)
            if dropall:
                self.dismiss.append(fts[0])
        X.drop(columns=self.dismiss, inplace=True)
        return X

    def getDismissed(self):
        return self.dismiss

    def getVars(self):
        return self.features


class LogRtTransformer(BaseEstimator, TransformerMixin):
    """Applies log, cube root, or square root transforms to specified columns."""

    def __init__(self, log=[], cbrt=[], sqrt=[]):
        self.log = log
        self.cbrt = cbrt
        self.sqrt = sqrt

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        for col in self.log:
            X[col] = np.log(X[col])
        for col in self.cbrt:
            X[col] = np.cbrt(X[col])
        for col in self.sqrt:
            X[col] = np.sqrt(X[col])
        return X

    def getVars(self):
        return self.log, self.cbrt
