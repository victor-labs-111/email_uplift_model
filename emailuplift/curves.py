"""Qini and uplift curves (Radcliffe 2007).

Customers sorted by predicted uplift, best first; tied scores are taken as one
block. At each cut-off with n customers targeted (n_t treated, n_c control):

    qini(n)   = Y_t(n) - Y_c(n) * n_t / n_c       incremental visits, treated-scaled
    uplift(n) = (Y_t(n) / n_t - Y_c(n) / n_c) * n

Both start at (0, 0). Same definitions as sklift.metrics (checked in tests).
`area_above_random` = area under the qini curve minus the area under the
straight line from (0, 0) to (N, qini(N)), divided by N (so it's in "visits
per customer" units and comparable across test sets of different size).
"""
import numpy as np


def _cumulative(y, score, t):
    y, score, t = np.asarray(y, float), np.asarray(score, float), np.asarray(t, int)
    order = np.argsort(score, kind="mergesort")[::-1]
    y, score, t = y[order], score[order], t[order]
    cut = np.r_[np.where(np.diff(score))[0], len(score) - 1]  # last index of each tie block
    n = cut + 1
    n_t = np.cumsum(t)[cut]
    n_c = n - n_t
    y_t = np.cumsum(y * t)[cut]
    y_c = np.cumsum(y * (1 - t))[cut]
    return n, n_t, n_c, y_t, y_c


def qini_curve(y, score, t):
    n, n_t, n_c, y_t, y_c = _cumulative(y, score, t)
    q = y_t - y_c * np.divide(n_t, n_c, out=np.zeros_like(y_t), where=n_c != 0)
    return np.r_[0, n], np.r_[0.0, q]


def uplift_curve(y, score, t):
    n, n_t, n_c, y_t, y_c = _cumulative(y, score, t)
    u = (np.divide(y_t, n_t, out=np.zeros_like(y_t), where=n_t != 0)
         - np.divide(y_c, n_c, out=np.zeros_like(y_c), where=n_c != 0)) * n
    return np.r_[0, n], np.r_[0.0, u]


def area_above_random(y, score, t):
    x, q = qini_curve(y, score, t)
    model = np.trapz(q, x)
    random = 0.5 * x[-1] * q[-1]
    return float((model - random) / x[-1])
