from sklearn.model_selection import train_test_split


def split(df, seed=0):
    """60 / 20 / 20 by customer"""
    train, rest = train_test_split(df, test_size=0.4, random_state=seed, stratify=df["treatment"])
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest["treatment"])
    return train, valid, test
