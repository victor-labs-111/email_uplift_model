import numpy as np
import pandas as pd

DATA_FILE = "data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"


def load():
    df = pd.read_csv(DATA_FILE)
    df["customer_id"] = np.arange(len(df))  # no id in the file, row = customer
    return df


def comparison(df, arm="Womens E-Mail"):
    """one e-mail arm vs no e-mail"""
    sub = df[df.segment.isin([arm, "No E-Mail"])].copy()
    sub["treatment"] = (sub.segment == arm).astype(int)
    return sub.reset_index(drop=True)


# pre-period only. conversion and spend are outcomes like visit (measured in
# the 2 weeks after the e-mail) and were in here by mistake. a conversion
# implies a visit, so it leaks the label.
PRE_TREATMENT = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]


def features(df):
    X = df[PRE_TREATMENT].copy()
    X = pd.get_dummies(X, columns=["zip_code", "channel"], dtype=float)
    return X
