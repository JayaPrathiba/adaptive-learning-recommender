from src import data
from src.models import knn


def test_knn_returns_probabilities():
    p = knn.predict(knn.train(data.load()), data.grid())
    assert p.shape == (100,)
    assert ((p >= 0) & (p <= 1)).all()
