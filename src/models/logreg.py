"""Owner: Member 2. Used by the website. Same columns as src/logistic_regression.py.
No scaling here: with it, the model learned no better than 'always quiz' in the live simulation."""
import pandas as pd
from sklearn.linear_model import LogisticRegression

resources = ['video', 'quiz', 'reading', 'coding']


def make_columns(table):
    columns = pd.DataFrame()
    for p in range(5):
        for r in resources:
            columns[f'profile{p}_{r}'] = ((table['profile'] == p) & (table['resource'] == r)).astype(int)
    for r in resources:
        columns[f'skill_{r}'] = (table['resource'] == r) * table['skill']
    columns['skill'] = table['skill']
    return columns


def train(df):
    model = LogisticRegression(max_iter=5000)
    model.fit(make_columns(df), df['feedback'])
    return model


def predict(model, df):
    return model.predict_proba(make_columns(df))[:, list(model.classes_).index(1)]
