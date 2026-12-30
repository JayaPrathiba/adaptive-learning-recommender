from src import data
from src.models import forest
from src.race import run


def test_forest_returns_probabilities():
    p = forest.predict(forest.train(data.load()), data.grid())
    assert p.shape == (100,)
    assert ((p >= 0) & (p <= 1)).all()


def test_forest_beats_random():
    assert run("Random Forest", 1500).regret.sum() < run("Random", 1500).regret.sum()
