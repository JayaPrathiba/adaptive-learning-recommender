"""Shared data and features. Change only after telling the team."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "clean.csv"
RESOURCES = ["video", "quiz", "reading", "coding"]
FEATURES = [f"profile={p}" for p in range(5)] + [f"resource={r}" for r in RESOURCES] + ["skill"]


def load():
    return pd.read_csv(CSV)


def features(df):
    """Model inputs. true_prob is never a feature."""
    profile = df.profile.to_numpy()[:, None] == np.arange(5)
    resource = df.resource.to_numpy(dtype=object)[:, None] == np.array(RESOURCES, dtype=object)
    return np.column_stack([profile, resource, df.skill.to_numpy() / 5]).astype(float)


def grid():
    """All 100 (profile, skill, resource) combinations, in [profile, skill-1, resource] order."""
    rows = [(p, s, r) for p in range(5) for s in range(1, 6) for r in RESOURCES]
    return pd.DataFrame(rows, columns=["profile", "skill", "resource"])


def true_table(df=None):
    """Simulator probabilities, shape (5, 5, 4). Used to score, never to train."""
    df = load() if df is None else df
    values = df.groupby(["profile", "skill", "resource"]).true_prob.first()
    g = grid()
    return values.loc[list(zip(g.profile, g.skill, g.resource))].to_numpy().reshape(5, 5, 4)
