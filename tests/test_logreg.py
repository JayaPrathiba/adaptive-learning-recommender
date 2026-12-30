from src import data
from src.models import logreg


def test_logreg_returns_probabilities():
    p = logreg.predict(logreg.train(data.load()), data.grid())
    assert p.shape == (100,)
    assert ((p >= 0) & (p <= 1)).all()
