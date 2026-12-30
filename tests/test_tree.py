from src import data
from src.models import tree


def test_tree_returns_probabilities():
    p = tree.predict(tree.train(data.load()), data.grid())
    assert p.shape == (100,)
    assert ((p >= 0) & (p <= 1)).all()
