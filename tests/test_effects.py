import numpy as np
import pytest

from emailuplift.effects import ate


def test_spec_example():
    # 12 visits per 100 treated, 9 per 100 controls -> 3 percentage points
    y = np.r_[np.ones(12), np.zeros(88), np.ones(9), np.zeros(91)]
    t = np.r_[np.ones(100), np.zeros(100)]
    r = ate(y, t)
    assert r["ate"] == pytest.approx(0.03)
    assert r["ci_low"] < 0.03 < r["ci_high"]


def test_policy_denominator_is_all_customers():
    from emailuplift.effects import policy_value

    y = np.array([1, 0, 1, 0])
    t = np.array([1, 0, 0, 1])
    target = np.array([True, True, False, False])
    # targeted contributions 2 + 0, divided by N=4 (not |S|=2)
    assert policy_value(y, t, target, 0.5) == pytest.approx(0.5)
