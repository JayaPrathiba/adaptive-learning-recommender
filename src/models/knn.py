"""KNN version used by the website."""
from sklearn.neighbors import KNeighborsClassifier

from src import data


def train(df):
    model = KNeighborsClassifier(n_neighbors=25)
    model.fit(data.features(df), df.feedback)
    return model


def predict(model, df):
    """Probability of positive feedback for each row."""
    return model.predict_proba(data.features(df))[:, 1]
