"""Hillstrom MineThatData e-mail experiment (March 2008).

64,000 customers who bought in the last 12 months, randomly split into three
equal arms: Mens E-Mail, Womens E-Mail, No E-Mail. Outcomes (visit,
conversion, spend) cover the two weeks after the e-mail.

There is no customer id in the file, one row = one customer, so the row number
is used as `customer_id`. Some rows are exact copies of others (identical
pre-period profile and outcomes, e.g. many customers sit at the $29.99 history
floor); they are different customers and are kept.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path("data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")

ARMS = {"mens": "Mens E-Mail", "womens": "Womens E-Mail", "control": "No E-Mail"}

# everything measured before the e-mail went out. visit / conversion / spend are
# outcomes and segment is the assignment, so none of them can be a feature.
# history_segment is just a binned copy of history, left out.
PRE_TREATMENT = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
POST_TREATMENT = ["segment", "visit", "conversion", "spend"]

# design propensities under equal randomisation
DESIGN_P = {"womens": 0.5, "mens": 0.5, "any": 2 / 3}


def load(path=DATA_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, see data/README.md")
    df = pd.read_csv(path)
    expected = set(PRE_TREATMENT) | set(POST_TREATMENT) | {"history_segment"}
    if set(df.columns) != expected:
        raise ValueError(f"unexpected columns: {sorted(set(df.columns) ^ expected)}")
    if not set(df["segment"]) <= set(ARMS.values()):
        raise ValueError(f"unknown segment values {set(df['segment']) - set(ARMS.values())}")
    df.insert(0, "customer_id", np.arange(len(df)))
    return df


def comparison(df, which="womens"):
    """Rows and treatment indicator for one prespecified comparison.

    womens / mens : that e-mail vs no e-mail (other e-mail arm dropped), p = 1/2
    any           : either e-mail vs no e-mail (all rows), p = 2/3
    """
    if which in ("womens", "mens"):
        sub = df[df["segment"].isin([ARMS[which], ARMS["control"]])].copy()
        sub["treatment"] = (sub["segment"] == ARMS[which]).astype(int)
    elif which == "any":
        sub = df.copy()
        sub["treatment"] = (sub["segment"] != ARMS["control"]).astype(int)
    else:
        raise ValueError("which must be 'womens', 'mens' or 'any'")
    return sub.reset_index(drop=True), DESIGN_P[which]


def features(df):
    """Numeric design matrix from pre-treatment columns only."""
    X = df[PRE_TREATMENT].copy()
    X["log_history"] = np.log1p(X.pop("history"))
    X = pd.get_dummies(X, columns=["zip_code", "channel"], dtype=float)
    return X.astype(float)
