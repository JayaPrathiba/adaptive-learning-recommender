"""Fair comparison over 10 episode-grouped splits. Run: python -m src.evaluate"""
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src import data
from src.registry import MODELS


def recommendation_reward(module, model, truth):
    """Average true success probability of the resource the model ranks first."""
    scores = module.predict(model, data.grid()).reshape(5, 5, 4)
    picks = scores.argmax(axis=2)
    return float(np.take_along_axis(truth, picks[..., None], axis=2).mean())


def compare(splits=10):
    df, rows = data.load(), []
    truth = data.true_table(df)
    splitter = GroupShuffleSplit(n_splits=splits, test_size=0.2, random_state=42)
    for split, (tr, te) in enumerate(splitter.split(df, groups=df.episode)):
        train, test = df.iloc[tr], df.iloc[te]
        for name, module in MODELS.items():
            model = module.train(train)
            prob = module.predict(model, test)
            pred = (prob >= 0.5).astype(int)
            rows.append({
                "model": name, "split": split,
                "accuracy": accuracy_score(test.feedback, pred),
                "precision": precision_score(test.feedback, pred),
                "recall": recall_score(test.feedback, pred),
                "f1": f1_score(test.feedback, pred),
                "roc_auc": roc_auc_score(test.feedback, prob),
                "recommendation_reward": recommendation_reward(module, model, truth),
            })
    return pd.DataFrame(rows)


def main():
    if not MODELS:
        print("No models merged yet.")
        return
    results = compare()
    summary = results.drop(columns="split").groupby("model").agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.sort_values("recommendation_reward_mean", ascending=False)
    (data.ROOT / "results").mkdir(exist_ok=True)
    (data.ROOT / "models").mkdir(exist_ok=True)
    summary.to_csv(data.ROOT / "results" / "comparison.csv")
    print(summary.T.to_string())
    best = summary.index[0]
    with open(data.ROOT / "models" / "best_model.pkl", "wb") as f:
        pickle.dump({"name": best, "model": MODELS[best].train(data.load())}, f)


if __name__ == "__main__":
    main()
