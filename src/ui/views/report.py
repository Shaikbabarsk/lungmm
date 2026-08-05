"""Patient report page: show last analysis result."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_result_banner
from src.ui.theme import SECTION_GAP_HTML, page_title, section_heading


def render() -> None:
    st.markdown(page_title("Patient Report"), unsafe_allow_html=True)

    result = st.session_state.get("last_result")
    if not result:
        st.warning("No analysis yet. Go to **Detection**, upload a CT, and click Analyze.")
        return

    st.markdown(section_heading("Uploaded images"), unsafe_allow_html=True)
    cols = st.columns([1.4, 1.4, 1.2])
    ct_bytes = st.session_state.get("last_ct_bytes")
    xray_bytes = st.session_state.get("last_xray_bytes")
    with cols[0]:
        if ct_bytes:
            st.image(ct_bytes, caption="CT", use_container_width=True)
    with cols[1]:
        if xray_bytes:
            st.image(xray_bytes, caption="X-ray", use_container_width=True)
        else:
            st.caption("No X-ray on file for this visit.")

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)
    st.markdown(section_heading("Prediction result"), unsafe_allow_html=True)
    render_result_banner(result)

    clinical = st.session_state.get("last_clinical") or {}
    if clinical:
        with st.expander("Clinical inputs used"):
            st.json(clinical)
