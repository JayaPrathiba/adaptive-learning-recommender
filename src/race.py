"""Online race and preference drift.

Each model starts from random recommendations, then mostly recommends its best
guess and sometimes explores (contextual epsilon-greedy), retraining as it goes.
"""
import numpy as np
import pandas as pd

from src import data
from src.registry import MODELS

WARMUP, RETRAIN_EVERY = 200, 200


def drifted(truth):
    """Preferences change: each resource takes over the next one's probability."""
    return np.roll(truth, 1, axis=2)


def run(name, rounds=3000, epsilon=0.1, drift_at=None, mode="retrain", window=600, seed=0,
        truth=None, profile=None):
    """mode: 'retrain' learns from recent rows; 'freeze' stops learning at drift_at."""
    rng_context = np.random.default_rng([seed, 1])
    rng_reward = np.random.default_rng([seed, 2])
    rng_policy = np.random.default_rng([seed, 3])
    truth = data.true_table() if truth is None else truth
    profiles = rng_context.integers(0, 5, rounds)
    if profile is not None:
        profiles[:] = profile
    skills = rng_context.integers(1, 6, rounds)
    uniform = rng_reward.random(rounds)
    module = MODELS.get(name)
    history, table, rows = [], None, []
    for t in range(rounds):
        now = drifted(truth) if drift_at is not None and t >= drift_at else truth
        p, s = profiles[t], skills[t]
        if name == "Fixed (quiz)":
            arm = 1
        elif table is None or rng_policy.random() < epsilon:
            arm = int(rng_policy.integers(4))
        else:
            arm = int(table[p, s - 1].argmax())
        reward = int(uniform[t] < now[p, s - 1, arm])
        history.append((p, s, data.RESOURCES[arm], reward))
        rows.append((t + 1, p, data.RESOURCES[arm], reward, now[p, s - 1, arm], now[p, s - 1].max() - now[p, s - 1, arm]))
        frozen = mode == "freeze" and drift_at is not None and t >= drift_at
        if module and not frozen and t + 1 >= WARMUP and (t + 1 - WARMUP) % RETRAIN_EVERY == 0:
            seen = pd.DataFrame(history[-window:] if window else history,
                                columns=["profile", "skill", "resource", "feedback"])
            if seen.feedback.nunique() == 2:
                model = module.train(seen)
                table = module.predict(model, data.grid()).reshape(5, 5, 4)
    out = pd.DataFrame(rows, columns=["round", "profile", "resource", "feedback", "expected_reward", "regret"])
    out["cum_regret"] = out.regret.cumsum()
    return out
