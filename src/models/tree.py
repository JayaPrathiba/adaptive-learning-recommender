"""Owner: Member 3."""
from sklearn.tree import DecisionTreeClassifier

from src.data import FEATURES, features


def train(df):
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=0).fit(features(df), df.feedback)


def predict(model, df):
    proba = model.predict_proba(features(df))
    return proba[:, list(model.classes_).index(1)]


def explain(model, row):
    """The yes/no questions the tree asked for a one-row DataFrame."""
    x = features(row)
    tree = model.tree_
    steps = []
    for node in model.decision_path(x).indices:
        f = tree.feature[node]
        if f < 0:
            continue
        went_left = x[0, f] <= tree.threshold[node]
        if FEATURES[f] == "skill":
            level = round(tree.threshold[node] * 5, 1)
            steps.append(f"skill {'<=' if went_left else '>'} {level}")
        else:
            name, value = FEATURES[f].split("=")
            steps.append(f"{name} is {'not ' if went_left else ''}{value}")
    return steps
