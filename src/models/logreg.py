"""Owner: Member 2. Run: python -m src.models.logreg"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src import data


def inputs(df):
    """Shared features plus profile x resource and skill x resource."""
    x = data.features(df)
    profile, resource, skill = x[:, :5], x[:, 5:9], x[:, 9:]
    pairs = (profile[:, :, None] * resource[:, None, :]).reshape(len(df), 20)
    return np.column_stack([x, pairs, resource * skill])


def train(df):
    return LogisticRegression(max_iter=5000).fit(inputs(df), df.feedback)


def predict(model, df):
    return model.predict_proba(inputs(df))[:, list(model.classes_).index(1)]


if __name__ == "__main__":
    df = data.load()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    model = train(train_df)
    y_pred = model.predict(inputs(test_df))
    print("Accuracy:", accuracy_score(test_df.feedback, y_pred))
    print("Confusion matrix:\n", confusion_matrix(test_df.feedback, y_pred))
    print(classification_report(test_df.feedback, y_pred))

    profile = int(input("Enter the learner profile (0-4): "))
    skill = int(input("Enter the skill level (1-5): "))
    rows = pd.DataFrame({"profile": profile, "skill": skill, "resource": data.RESOURCES})
    rows["chance"] = predict(model, rows)
    print(rows)
    print("Recommended:", rows.resource[rows.chance.idxmax()])
