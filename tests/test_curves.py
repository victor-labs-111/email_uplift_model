import numpy as np
import pytest
from sklift.metrics import qini_curve as sk_qini
from sklift.metrics import uplift_curve as sk_uplift

from emailuplift.curves import area_above_random, qini_curve, uplift_curve


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 2000
    t = rng.integers(0, 2, n)
    score = np.round(rng.normal(size=n), 1)  # rounded -> lots of ties
    y = (rng.random(n) < 0.1 + 0.05 * t * (score > 0)).astype(int)
    return y, score, t


def test_qini_matches_sklift(data):
    y, s, t = data
    x1, q1 = qini_curve(y, s, t)
    x2, q2 = sk_qini(y, s, t)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_allclose(q1, q2)


def test_uplift_matches_sklift(data):
    y, s, t = data
    x1, u1 = uplift_curve(y, s, t)
    x2, u2 = sk_uplift(y, s, t)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_allclose(u1, u2)


def test_constant_score_is_random(data):
    y, _, t = data
    assert area_above_random(y, np.zeros(len(y)), t) == pytest.approx(0.0)


def test_informative_score_beats_random(data):
    y, s, t = data
    assert area_above_random(y, s, t) > area_above_random(y, -s, t)


def test_hand_example():
    # two treated visitors ranked first, then controls that visit
    y = np.array([1, 1, 0, 1, 0, 1])
    t = np.array([1, 1, 0, 0, 1, 0])
    s = np.array([6, 5, 4, 3, 2, 1])
    x, q = qini_curve(y, s, t)
    assert list(x) == [0, 1, 2, 3, 4, 5, 6]
    # after 3: Yt=2, Yc=0 -> 2 ; after 4: Yt=2, Yc=1, nt=2, nc=2 -> 1 ; after 6: 2 - 2*3/3 = 0
    assert q[3] == pytest.approx(2.0) and q[4] == pytest.approx(1.0) and q[6] == pytest.approx(0.0)
