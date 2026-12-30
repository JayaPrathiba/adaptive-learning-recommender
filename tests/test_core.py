import numpy as np

from src import data
from src.clean_data import RAW, clean
from src.race import run


def test_clean_data_is_valid():
    df, _ = clean(__import__("pandas").read_csv(RAW))
    assert not df.isna().any().any()
    assert not df.duplicated(["episode", "step"]).any()


def test_true_prob_is_not_a_feature():
    df = data.load()
    changed = df.assign(true_prob=0.0, feedback=0)
    assert np.array_equal(data.features(df), data.features(changed))


def test_baselines_run():
    for name in ["Random", "Fixed (quiz)"]:
        assert len(run(name, rounds=300)) == 300
