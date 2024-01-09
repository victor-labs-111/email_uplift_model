import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


class Response:
    """P(visit | x, e-mailed). ranks likely visitors, not persuadable ones"""
    name = "response"

    def fit(self, X, t, y):
        t = np.asarray(t)
        self.m = _clf().fit(X[t == 1], np.asarray(y)[t == 1])
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class SLearner:
    name = "s_learner"

    def _design(self, X, t):
        Z = X.copy()
        Z["t"] = t
        # without t*x terms a logistic s-learner ranks everyone by baseline only
        for c in X.columns:
            Z[f"t_x_{c}"] = t * X[c].values
        return Z

    def fit(self, X, t, y):
        self.m = _clf().fit(self._design(X, np.asarray(t)), y)
        return self

    def score(self, X):
        one, zero = np.ones(len(X)), np.zeros(len(X))
        return self.m.predict_proba(self._design(X, one))[:, 1] - self.m.predict_proba(self._design(X, zero))[:, 1]


class TLearner:
    name = "t_learner"

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y)
        self.m1 = _clf().fit(X[t == 1], y[t == 1])
        self.m0 = _clf().fit(X[t == 0], y[t == 0])
        return self

    def score(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransform:
    """jaskowski & jaroszewicz. the 0/1 version (z = ty + (1-t)(1-y),
    uplift = 2P(z=1)-1) only works with a 50/50 split. for "any e-mail" p = 2/3,
    so use the transformed outcome instead: z = T Y / p - (1-T) Y / (1-p) has
    E[z | x] = uplift(x), regress z on x"""
    name = "class_transform"

    def __init__(self, p):
        self.p = p

    def fit(self, X, t, y):
        t, y = np.asarray(t, float), np.asarray(y, float)
        z = t * y / self.p - (1 - t) * y / (1 - self.p)
        self.m = make_pipeline(StandardScaler(), LinearRegression()).fit(X, z)
        return self

    def score(self, X):
        return self.m.predict(X)


def all_models(p):
    return [Response(), SLearner(), TLearner(), ClassTransform(p)]
