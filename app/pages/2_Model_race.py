import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import data  # noqa: E402
from src.race import run  # noqa: E402
from src.registry import MODELS  # noqa: E402

st.title("Model race")
st.caption("SIMULATED learners. Each policy learns from its own feedback.")

who = st.selectbox("Learners", ["All profiles", 0, 1, 2, 3, 4])
rounds = st.slider("Interactions", 2000, 5000, 3000, 500)
epsilon = st.slider("Exploration (epsilon)", 0.0, 0.5, 0.1, 0.05)
st.write("Change how helpful each resource is:")
change = [st.slider(r, -0.3, 0.3, 0.0, 0.05) for r in data.RESOURCES]


@st.cache_data
def race(who, rounds, epsilon, change):
    truth = np.clip(data.true_table() + np.array(change), 0, 1)
    profile = None if who == "All profiles" else who
    out = {}
    for name in list(MODELS) + ["Fixed (quiz)", "Random"]:
        out[name] = pd.concat(
            [run(name, rounds, epsilon, truth=truth, profile=profile, seed=s).assign(seed=s) for s in range(3)])
    return out


if st.button("Run race"):
    with st.spinner("Running..."):
        st.session_state.result = race(who, rounds, epsilon, tuple(change))

if "result" in st.session_state:
    result = st.session_state.result
    st.subheader("Cumulative reward (average of 3 runs)")
    curves = pd.DataFrame(
        {n: d.groupby("round").feedback.mean().cumsum() for n, d in result.items()})
    st.line_chart(curves)
    st.dataframe(curves.iloc[-1].sort_values(ascending=False).rename("total reward"))
    name = st.selectbox("Details for", list(result))
    d = result[name]
    st.write("Positive feedback rate by profile and resource")
    st.dataframe(d.pivot_table(index="profile", columns="resource", values="feedback").round(2))
    st.write("Times each resource was recommended")
    st.dataframe(d.pivot_table(index="profile", columns="resource", values="round",
                               aggfunc="count", fill_value=0))
