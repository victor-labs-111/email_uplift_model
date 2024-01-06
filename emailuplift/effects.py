"""Average effects, balance and policy values.

ATE on a randomised subset = difference in visit rates (treated - control).

Policy value (incremental visits): for a targeting set S chosen from x only,
    Δ(S) = (1/N) Σ_i 1(i ∈ S) [ T_i Y_i / p  -  (1 - T_i) Y_i / (1 - p) ]
with p the design propensity and N = ALL customers being evaluated (not |S|),
i.e. extra visits per customer in the population compared with e-mailing
nobody. Multiply by 1000 for "per 1,000 customers". Divide by |S|/N for
"per e-mail sent".
"""
import numpy as np
import pandas as pd
from scipy import stats


def ate(y, t):
    y, t = np.asarray(y, float), np.asarray(t, int)
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = stats.norm.ppf(0.975)
    return {"treated_rate": p1, "control_rate": p0, "ate": p1 - p0, "se": se,
            "ci_low": p1 - p0 - z * se, "ci_high": p1 - p0 + z * se, "n_treated": int(n1), "n_control": int(n0)}


def balance(X, t):
    """standardised mean difference per pre-treatment feature"""
    t = np.asarray(t, int)
    rows = []
    for c in X.columns:
        a, b = X.loc[t == 1, c], X.loc[t == 0, c]
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append({"feature": c, "mean_treated": a.mean(), "mean_control": b.mean(),
                     "smd": 0.0 if pooled == 0 else (a.mean() - b.mean()) / pooled})
    return pd.DataFrame(rows)


def ipw_terms(y, t, p):
    """per-customer contribution if targeted: T Y / p - (1-T) Y / (1-p)"""
    y, t = np.asarray(y, float), np.asarray(t, int)
    return t * y / p - (1 - t) * y / (1 - p)


def policy_value(y, t, target, p):
    """Δ(S) as defined above; target is a boolean array (who gets the e-mail)"""
    target = np.asarray(target, bool)
    return float(np.sum(ipw_terms(y, t, p)[target]) / len(target))


def bootstrap_policies(y, t, targets, p, n_boot=2000, seed=0):
    """customer-level bootstrap of Δ for several policies at once (paired: the
    same resampled customers for every policy). targets: dict name -> bool array.
    Returns (draws DataFrame [n_boot x policies])."""
    rng = np.random.default_rng(seed)
    w = ipw_terms(y, t, p)
    n = len(w)
    contrib = {k: w * np.asarray(v, bool) for k, v in targets.items()}
    draws = {k: np.empty(n_boot) for k in targets}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, c in contrib.items():
            draws[k][b] = c[idx].sum() / n
    return pd.DataFrame(draws)
