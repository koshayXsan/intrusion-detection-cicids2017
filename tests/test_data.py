import numpy as np
import pandas as pd
import pytest

import data
from train import score


@pytest.fixture
def raw(tmp_path):
    """A small fake file with the same problems as the real one."""
    rng = np.random.default_rng(0)
    counts = {"BENIGN": 3000, "DDoS": 800, "Heartbleed": 11}
    label = np.repeat(list(counts), list(counts.values()))
    n = len(label)
    size = rng.lognormal(5, 3, n)
    df = pd.DataFrame({
        " Destination Port": rng.integers(1, 60000, n),
        " Flow Duration": rng.lognormal(8, 4, n),
        "Total Bytes": size,
        " Total Bytes Copy": size * 2,          # says the same thing as Total Bytes
        "Flow Bytes/s": rng.normal(0, 100, n),
        " Always Zero": 0,
        " Label": label,
    })
    df.loc[5, "Flow Bytes/s"] = np.inf
    df.loc[6, "Flow Bytes/s"] = np.nan
    df = pd.concat([df, df.head(200)])          # repeats
    df.loc[len(df)] = np.nan                    # the empty row at the end
    path = tmp_path / "combine.csv"
    df.to_csv(path, index=False)
    return path


def test_load_removes_repeats_ports_and_empty_rows(raw):
    df = data.load(raw)
    assert len(df) == 3811
    assert "Destination Port" not in df
    assert df["Label"].notna().all()


def test_no_row_is_in_two_splits(raw):
    parts = data.split(data.load(raw))
    rows = [set(map(tuple, p.drop(columns="Label").to_numpy().astype(str))) for p in parts]
    assert not (rows[0] & rows[1] or rows[0] & rows[2] or rows[1] & rows[2])
    assert all("Heartbleed" in set(p["Label"]) for p in parts)


def test_preprocessor_only_learns_from_training_rows(raw):
    train, _, test = data.split(data.load(raw))
    prep = data.Preprocessor().fit(train)
    before = prep.transform(train)
    assert np.isfinite(before).all()
    assert "Always Zero" not in prep.columns and "Total Bytes Copy" not in prep.columns

    test = test.copy()
    test["Flow Duration"] = 1e12
    prep.transform(test)
    assert np.array_equal(before, prep.transform(train))


def test_balance_limits_common_and_adds_rare():
    y = np.array([0] * 500 + [1] * 100 + [2] * 7)
    x = np.random.default_rng(0).normal(size=(len(y), 4)).astype("float32")
    new_x, new_y = data.balance(x, y, most=200, least=50)
    assert np.bincount(new_y).tolist() == [200, 100, 50]
    assert len(new_x) == len(new_y)


def test_score_counts_a_wrong_attack_name_as_caught():
    labels = ["BENIGN", "DDoS", "PortScan"]
    true = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    guess = np.array([0, 0, 0, 1, 1, 2, 2, 0])
    s = score(true, guess, labels)
    assert s["attacks_caught"] == 0.75
    assert s["false_alarms"] == 0.25
    assert s["accuracy"] == 0.625
