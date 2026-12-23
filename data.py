"""Load CIC-IDS2017, clean it, split it and get it ready for the models.

The order matters: split first, then learn anything (medians, scaling, balancing) from the
training part only. Otherwise the test rows leak into training and the scores look too good.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
NORMAL = "BENIGN"


def download():
    """Returns the path to the CSV. It's kept in kagglehub's cache, so it only downloads once."""
    from pathlib import Path

    import kagglehub
    folder = Path(kagglehub.dataset_download("sweety18/cicids2017-full-dataset"))
    return next(folder.rglob("combine.csv"))


def load(path):
    """Read the CSV and drop rows that are broken or repeated."""
    # Ports are left out so the models can't just memorise which port each attack used.
    df = pd.read_csv(path, usecols=lambda c: c.strip() != "Destination Port", low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].str.strip()

    # The file holds a lot of identical rows. If one copy lands in training and another in
    # the test set, the model has already seen the answer.
    before = len(df)
    df = df.drop_duplicates(ignore_index=True)
    print(f"{before:,} rows, {before - len(df):,} repeats removed, {len(df):,} left")

    numbers = df.columns.drop("Label")
    df[numbers] = df[numbers].astype("float32")
    return df


def sample(df, fraction=0.05, at_least=500):
    """A small copy for test runs that still has every label in it."""
    parts = [g.sample(min(len(g), max(at_least, int(len(g) * fraction))), random_state=SEED)
             for _, g in df.groupby("Label")]
    return pd.concat(parts, ignore_index=True)


def split(df):
    """60% training, 20% validation, 20% test, with the same mix of labels in each."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df["Label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["Label"], random_state=SEED)
    return train, val, test


class Preprocessor:
    """Turns raw rows into model input. Everything is learned from the training rows."""

    def __init__(self, max_correlation=0.95):
        self.max_correlation = max_correlation

    def _clean(self, df):
        x = df[self.columns].replace([np.inf, -np.inf], np.nan).fillna(self.medians)
        # Some values are millions of times bigger than others. A log shrinks the big ones
        # without cutting them off.
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, train):
        x = train.drop(columns="Label").replace([np.inf, -np.inf], np.nan)
        self.columns = list(x.columns)
        self.medians = x.median()

        x = self._clean(train)
        x = x.loc[:, x.nunique() > 1]
        corr = x.corr().abs().to_numpy()
        upper = np.triu(corr, k=1)
        self.columns = [c for i, c in enumerate(x.columns)
                        if not (upper[:, i] > self.max_correlation).any()]
        self.scaler = StandardScaler().fit(x[self.columns])
        return self

    def transform(self, df):
        return self.scaler.transform(self._clean(df)).astype("float32")


def balance(x, y, most=50_000, least=5_000):
    """Even out the training rows: fewer of the common labels, more of the rare ones.

    Only ever use this on training data. The made-up rows from SMOTE must not be tested on.
    """
    rng = np.random.default_rng(SEED)
    keep = [rng.permutation(np.flatnonzero(y == label))[:most] for label in np.unique(y)]
    keep = rng.permutation(np.concatenate(keep))
    x, y = x[keep], y[keep]

    labels, counts = np.unique(y, return_counts=True)
    rare = {int(a): least for a, n in zip(labels, counts) if n < least}
    if rare:
        neighbours = min(5, counts.min() - 1)
        x, y = SMOTE(sampling_strategy=rare, k_neighbors=neighbours,
                     random_state=SEED).fit_resample(x, y)
    return x, y
