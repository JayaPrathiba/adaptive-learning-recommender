"""Validate and clean the raw CSV. Run: python -m src.clean_data"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "14_learning_resource_recommendation_simulation.csv"
CLEAN = ROOT / "data" / "processed" / "clean.csv"
REPORT = ROOT / "docs" / "cleaning_report.md"
NAMES = {
    "episode_id": "episode", "step": "step", "simulated_learner_profile": "profile",
    "skill_level_1_to_5": "skill", "selected_resource": "resource",
    "simulated_positive_feedback": "feedback", "simulated_reward_probability": "true_prob",
}


def clean(df):
    """Return (clean frame, dict of what was found and removed)."""
    df = df.rename(columns=NAMES)[list(NAMES.values())].copy()
    report = {"raw rows": len(df), "missing values": int(df.isna().sum().sum())}
    df = df.dropna()
    df["resource"] = df.resource.astype(str).str.strip().str.lower()
    valid = (df.profile.isin(range(5)) & df.skill.isin(range(1, 6)) & df.feedback.isin([0, 1])
             & df.resource.isin(["video", "quiz", "reading", "coding"]) & df.true_prob.between(0, 1))
    report["invalid rows removed"] = int((~valid).sum())
    df = df[valid]
    repeated = df.duplicated(["episode", "step"])
    report["duplicate episode/step rows removed"] = int(repeated.sum())
    df = df[~repeated]
    for col in ["episode", "step", "profile", "skill", "feedback"]:
        df[col] = df[col].astype(int)
    report["clean rows"] = len(df)
    return df.sort_values(["episode", "step"]).reset_index(drop=True), report


def main():
    df, report = clean(pd.read_csv(RAW))
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    lines = ["# Cleaning report (SYNTHETIC data)", ""] + [f"- {k}: {v}" for k, v in report.items()]
    lines += ["", "Rows with the same features are kept: they are separate simulated events."]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
