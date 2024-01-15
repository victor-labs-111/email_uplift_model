import numpy as np
import pandas as pd
import pytest

from emailuplift.data import POST_TREATMENT, comparison, features, load
from emailuplift.models import ClassTransform, SLearner, all_models
from emailuplift.splits import check_disjoint, make_splits

COLS = ["recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie", "channel",
        "segment", "visit", "conversion", "spend"]


@pytest.fixture
def csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    seg = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    df = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history_segment": "1) $0 - $100", "history": rng.uniform(30, 500, n),
        "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n), "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n), "segment": seg,
        "visit": rng.integers(0, 2, n), "conversion": 0, "spend": 0.0,
    })[COLS]
    path = tmp_path / "hillstrom.csv"
    df.to_csv(path, index=False)
    return path


def test_load_adds_customer_id(csv):
    df = load(csv)
    assert list(df["customer_id"]) == list(range(300))


def test_comparisons(csv):
    df = load(csv)
    w, p = comparison(df, "womens")
    assert p == 0.5 and set(w["segment"]) == {"Womens E-Mail", "No E-Mail"}
    assert (w["treatment"] == (w["segment"] == "Womens E-Mail")).all()
    a, p = comparison(df, "any")
    assert p == pytest.approx(2 / 3) and len(a) == 300
    with pytest.raises(ValueError):
        comparison(df, "both")


def test_no_post_treatment_features(csv):
    X = features(load(csv))
    for c in POST_TREATMENT + ["history", "history_segment", "customer_id"]:
        assert not any(col == c or col.startswith(c + "_") for col in X.columns), c


def test_splits_disjoint_and_stratified(csv):
    df = load(csv)
    s = make_splits(df)
    sizes = check_disjoint(s)
    assert sum(sizes.values()) == 300
    m = df.merge(s, on="customer_id")
    share = m.groupby("segment")["split"].apply(lambda x: (x == "train").mean())
    assert share.between(0.55, 0.65).all()
    assert s.equals(make_splits(df))  # same seed, same split


def test_duplicate_customer_detected():
    s = pd.DataFrame({"customer_id": [1, 1], "split": ["train", "test"]})
    with pytest.raises(ValueError):
        check_disjoint(s)


def test_models_score_shape(csv):
    sub, p = comparison(load(csv), "womens")
    X, t, y = features(sub), sub["treatment"].values, sub["visit"].values
    for m in all_models(p):
        assert m.fit(X, t, y).score(X).shape == (len(X),)


def test_class_transform_recovers_constant_effect():
    rng = np.random.default_rng(3)
    n = 40000
    X = pd.DataFrame({"x": rng.normal(size=n)})
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.10 + 0.04 * t).astype(int)
    m = ClassTransform(0.5, base="logit").fit(X, t, y)
    assert m.score(X).mean() == pytest.approx(0.04, abs=0.01)


def test_linear_s_learner_has_interactions():
    X = pd.DataFrame({"a": [0.0, 1.0]})
    Z = SLearner("logit")._design(X, np.array([1, 1]))
    assert "t_x_a" in Z.columns
