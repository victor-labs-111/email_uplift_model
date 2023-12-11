import numpy as np
from scipy import stats


def ate(y, t):
    """difference in visit rates treated - control, normal approx CI"""
    y, t = np.asarray(y, float), np.asarray(t, int)
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = stats.norm.ppf(0.975)
    return {"treated_rate": p1, "control_rate": p0, "ate": p1 - p0, "se": se,
            "ci_low": p1 - p0 - z * se, "ci_high": p1 - p0 + z * se, "n_treated": int(n1), "n_control": int(n0)}
