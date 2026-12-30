"""Owner: Member 4."""
from sklearn.ensemble import RandomForestClassifier

from src.data import features


def train(df):
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=20, random_state=0)
    return model.fit(features(df), df.feedback)


def predict(model, df):
    proba = model.predict_proba(features(df))
    return proba[:, list(model.classes_).index(1)]
