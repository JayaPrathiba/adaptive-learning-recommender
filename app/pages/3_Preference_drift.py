import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.race import run  # noqa: E402
from src.registry import MODELS  # noqa: E402

st.title("Preference drift")
st.caption("Halfway through, learner preferences change (simulated).")
name = st.selectbox("Model", list(MODELS))


@st.cache_data
def curves(name):
    out = {}
    for label, mode in [("stops learning", "freeze"), ("keeps retraining", "retrain")]:
        runs = [run(name, 4000, drift_at=2000, mode=mode, seed=s).expected_reward for s in range(3)]
        out[label] = sum(runs) / len(runs)
    return pd.DataFrame(out).rolling(200, min_periods=50).mean()


with st.spinner("Running..."):
    result = curves(name)
st.line_chart(result)
st.write("Average success chance after the change")
st.dataframe(result.iloc[2500:].mean().round(3).rename("reward"))
