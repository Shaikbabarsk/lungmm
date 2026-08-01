"""LungMM-Detect Streamlit application shell."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.pages import dashboard, history, new_case, patient_detail
from src.utils.constants import DISCLAIMER

st.set_page_config(
    page_title="LungMM-Detect",
    layout="wide",
)

NAV_ITEMS = ["Dashboard", "New Case", "History", "Patient Detail"]

st.sidebar.title("LungMM-Detect")
st.sidebar.caption(DISCLAIMER)

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"

# Keep radio in sync with programmatic navigation
try:
    default_index = NAV_ITEMS.index(st.session_state["nav_page"])
except ValueError:
    default_index = 0

page = st.sidebar.radio("Navigation", NAV_ITEMS, index=default_index)
if page != st.session_state["nav_page"]:
    st.session_state["nav_page"] = page

current = st.session_state["nav_page"]
if current == "Dashboard":
    dashboard.render()
elif current == "New Case":
    new_case.render()
elif current == "History":
    history.render()
else:
    patient_detail.render()
