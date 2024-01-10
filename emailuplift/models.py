"""Scoring rules for targeting. Each has fit(X, t, y) and score(X) -> higher =
e-mail first.

response   : P(visit | x, e-mailed), fit on treated customers only. Ranks who
             is likely to visit, not who visits *because of* the e-mail.
s_learner  : one model on [x, t] (+ t*x interactions for the linear version),
             uplift = f(x, 1) - f(x, 0)
t_learner  : separate models for treated and control, uplift = f1(x) - f0(x)
class_transform : Jaskowski & Jaroszewicz 2012. With design propensity p,
             Z = T Y / p - (1-T) Y / (1-p) has E[Z | x] = uplift(x); here we
             regress Z on x (works for any p, = the 0/1 trick when p = 1/2)
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def _clf(base):
    if base == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if base == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=100, random_state=SEED)
    raise ValueError("base must be 'logit' or 'gbm'")


def _reg(base):
    if base == "logit":  # linear model for the transformed outcome
        return make_pipeline(StandardScaler(), LinearRegression())
    if base == "gbm":
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=100, random_state=SEED)
    raise ValueError("base must be 'logit' or 'gbm'")


class Response:
    def __init__(self, base="gbm"):
        self.base = base
        self.name = f"response_{base}"

    def fit(self, X, t, y):
        t = np.asarray(t)
        self.m = _clf(self.base).fit(X[t == 1], np.asarray(y)[t == 1])
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class SLearner:
    def __init__(self, base="gbm"):
        self.base = base
        self.name = f"s_learner_{base}"

    def _design(self, X, t):
        Z = X.copy()
        Z["t"] = t
        if self.base == "logit":  # without interactions a linear S-learner gives the same uplift sign for everyone
            for c in X.columns:
                Z[f"t_x_{c}"] = t * X[c].values
        return Z

    def fit(self, X, t, y):
        self.m = _clf(self.base).fit(self._design(X, np.asarray(t)), y)
        return self

    def score(self, X):
        one, zero = np.ones(len(X)), np.zeros(len(X))
        return (self.m.predict_proba(self._design(X, one))[:, 1]
                - self.m.predict_proba(self._design(X, zero))[:, 1])


class TLearner:
    def __init__(self, base="gbm"):
        self.base = base
        self.name = f"t_learner_{base}"

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y)
        self.m1 = _clf(self.base).fit(X[t == 1], y[t == 1])
        self.m0 = _clf(self.base).fit(X[t == 0], y[t == 0])
        return self

    def score(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransform:
    def __init__(self, p, base="gbm"):
        self.p, self.base = p, base
        self.name = f"class_transform_{base}"

    def fit(self, X, t, y):
        t, y = np.asarray(t, float), np.asarray(y, float)
        z = t * y / self.p - (1 - t) * y / (1 - self.p)
        self.m = _reg(self.base).fit(X, z)
        return self

    def score(self, X):
        return self.m.predict(X)


def all_models(p):
    out = [Response("logit"), Response("gbm")]
    for base in ("logit", "gbm"):
        out += [SLearner(base), TLearner(base), ClassTransform(p, base)]
    return out
