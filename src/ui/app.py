"""LungMM-Detect Streamlit application shell."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.pages import detection, report
from src.utils.constants import DISCLAIMER

st.set_page_config(
    page_title="LungMM-Detect",
    layout="wide",
)

st.sidebar.title("LungMM-Detect")
st.sidebar.caption(DISCLAIMER)
page = st.sidebar.radio("Navigation", ["Detection", "Patient Report"], index=0)

if page == "Detection":
    detection.render()
else:
    report.render()
