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


def features(df):
    X = df.drop(columns=["segment", "visit", "treatment", "customer_id", "history_segment"])
    X = pd.get_dummies(X, columns=["zip_code", "channel"], dtype=float)
    return X
