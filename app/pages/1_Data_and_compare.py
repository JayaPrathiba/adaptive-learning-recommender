import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src import data  # noqa: E402
from src.evaluate import compare  # noqa: E402

st.title("Data and model comparison")
df = data.load()
st.write("Positive feedback rate by profile and resource (simulated)")
st.dataframe(df.pivot_table(index="profile", columns="resource", values="feedback").round(2))
st.bar_chart(df.resource.value_counts())


@st.cache_data
def results():
    return compare()


table = results().drop(columns="split").groupby("model").mean()
st.write("Mean over 10 train/test splits, grouped by episode")
st.dataframe(table.round(3))
st.bar_chart(table["recommendation_reward"])
