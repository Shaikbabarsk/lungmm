"""LungMM-Detect Streamlit application shell with doctor auth gate."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.components import get_logged_in_doctor, inject_app_css, render_sidebar_doctor
from src.ui.views import auth, dashboard, history, new_case, patient_detail
from src.utils.constants import DISCLAIMER

st.set_page_config(
    page_title="LungMM-Detect",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_app_css()

doctor = get_logged_in_doctor()

st.sidebar.title("LungMM-Detect")
st.sidebar.caption(DISCLAIMER)

if doctor is None:
    auth.render()
    st.stop()

NAV_ITEMS = ["Dashboard", "New Case", "History", "Patient Details"]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"
# Older sessions used singular "Patient Detail"
elif st.session_state["nav_page"] == "Patient Detail":
    st.session_state["nav_page"] = "Patient Details"

# Apply programmatic navigation before the radio widget is created (cannot set
# st.session_state.nav_radio after the widget exists in the same run).
pending = st.session_state.pop("_nav_pending", None)
if pending is not None and pending in NAV_ITEMS:
    st.session_state["nav_radio"] = pending
    st.session_state["nav_page"] = pending
elif "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = st.session_state["nav_page"]
elif st.session_state["nav_radio"] not in NAV_ITEMS:
    st.session_state["nav_radio"] = st.session_state["nav_page"]

page = st.sidebar.radio("Navigation", NAV_ITEMS, key="nav_radio")
st.session_state["nav_page"] = page

render_sidebar_doctor(doctor)

current = st.session_state["nav_page"]
if current == "Dashboard":
    dashboard.render()
elif current == "New Case":
    new_case.render()
elif current == "History":
    history.render()
else:
    patient_detail.render()
