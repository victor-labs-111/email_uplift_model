"""Customer-level split into train / validation / test.

Done once on all 64,000 customers (stratified by arm) so every comparison
(womens, mens, any) uses the same customers in the same split. Saved to
results/splits.csv so it can be checked and reused.
"""
import numpy as np
import pandas as pd

FRACTIONS = {"train": 0.6, "valid": 0.2, "test": 0.2}
SEED = 20231207


def make_splits(df, seed=SEED):
    rng = np.random.default_rng(seed)
    out = pd.Series(index=df["customer_id"].values, dtype=object)
    for _, ids in df.groupby("segment")["customer_id"]:
        ids = rng.permutation(ids.values)
        n = len(ids)
        n_tr = int(round(FRACTIONS["train"] * n))
        n_va = int(round(FRACTIONS["valid"] * n))
        out[ids[:n_tr]] = "train"
        out[ids[n_tr:n_tr + n_va]] = "valid"
        out[ids[n_tr + n_va:]] = "test"
    return out.rename("split").rename_axis("customer_id").reset_index()


def check_disjoint(splits):
    """every customer in exactly one split"""
    if splits["customer_id"].duplicated().any():
        raise ValueError("a customer appears in more than one split")
    if splits["split"].isna().any():
        raise ValueError("a customer has no split")
    return splits["split"].value_counts().to_dict()
