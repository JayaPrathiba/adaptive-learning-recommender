"""Home and recommendation page. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import data  # noqa: E402
from src.registry import MODELS  # noqa: E402

st.title("Learning resource recommender")
st.warning("All data here is SIMULATED. It does not measure real learning.")

if not MODELS:
    st.info("No model has been merged yet. Each member adds one in src/models/.")
    st.stop()


@st.cache_resource
def trained(name):
    return MODELS[name].train(data.load())


profile = st.selectbox("Learner profile", range(5), index=3)
skill = st.slider("Skill level", 1, 5, 3)
name = st.selectbox("Model", list(MODELS))
rows = pd.DataFrame({"profile": profile, "skill": skill, "resource": data.RESOURCES})
rows["chance"] = MODELS[name].predict(trained(name), rows)
st.success(f"Recommended: {rows.loc[rows.chance.idxmax(), 'resource']}")
st.bar_chart(rows, x="resource", y="chance")
