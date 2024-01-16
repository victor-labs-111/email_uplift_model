import numpy as np
import pandas as pd
import pytest

from emailuplift.effects import ate, balance, bootstrap_policies, ipw_terms, policy_value


def test_spec_example():
    # 12 visits per 100 treated, 9 per 100 controls -> 3 percentage points
    y = np.r_[np.ones(12), np.zeros(88), np.ones(9), np.zeros(91)]
    t = np.r_[np.ones(100), np.zeros(100)]
    r = ate(y, t)
    assert r["ate"] == pytest.approx(0.03)
    assert r["treated_rate"] == pytest.approx(0.12) and r["control_rate"] == pytest.approx(0.09)
    assert r["ci_low"] < 0.03 < r["ci_high"]


def test_policy_denominator_is_all_customers():
    # 4 customers, target only the first two. p = 1/2
    y = np.array([1, 0, 1, 0])
    t = np.array([1, 0, 0, 1])
    target = np.array([True, True, False, False])
    # contributions of targeted: 1/0.5 = 2, and 0 -> sum 2, divided by N=4 (not |S|=2)
    assert policy_value(y, t, target, 0.5) == pytest.approx(0.5)


def test_email_everyone_is_horvitz_thompson():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 5000)
    y = (rng.random(5000) < 0.1 + 0.05 * t).astype(int)
    v = policy_value(y, t, np.ones(5000, bool), 0.5)
    ht = (y * t).sum() / 0.5 / 5000 - (y * (1 - t)).sum() / 0.5 / 5000
    assert v == pytest.approx(ht)
    # close to (not equal to) the difference in means, since the arms aren't exactly 50/50
    assert v == pytest.approx(ate(y, t)["ate"], abs=0.01)


def test_ipw_weights_two_thirds():
    w = ipw_terms([1, 1, 0], [1, 0, 1], 2 / 3)
    assert w == pytest.approx([1.5, -3.0, 0.0])


def test_nobody_is_zero():
    assert policy_value([1, 0, 1], [1, 0, 0], np.zeros(3, bool), 0.5) == 0.0


def test_bootstrap_paired_shapes():
    y = np.array([1, 0, 1, 0, 1, 1])
    t = np.array([1, 0, 0, 1, 1, 0])
    d = bootstrap_policies(y, t, {"a": np.ones(6, bool), "b": np.zeros(6, bool)}, 0.5, n_boot=50)
    assert d.shape == (50, 2)
    assert (d["b"] == 0).all()


def test_balance_smd():
    X = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "const": [1.0, 1, 1, 1]})
    b = balance(X, [1, 1, 0, 0]).set_index("feature")
    assert b.loc["x", "smd"] == pytest.approx(0.0)
    assert b.loc["const", "smd"] == 0.0
