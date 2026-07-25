"""Patient report page: show last analysis result."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_result_banner, show_disclaimer


def render() -> None:
    st.title("Patient Report")
    show_disclaimer()

    result = st.session_state.get("last_result")
    if not result:
        st.warning("No analysis yet. Go to **Detection**, upload a CT, and click Analyze.")
        return

    st.markdown("### Uploaded images")
    cols = st.columns(2)
    ct_bytes = st.session_state.get("last_ct_bytes")
    xray_bytes = st.session_state.get("last_xray_bytes")
    with cols[0]:
        if ct_bytes:
            st.image(ct_bytes, caption="CT", use_container_width=True)
    with cols[1]:
        if xray_bytes:
            st.image(xray_bytes, caption="X-ray", use_container_width=True)
        else:
            st.caption("No X-ray uploaded (CT-primary path).")

    st.markdown("### AI analysis")
    render_result_banner(result)

    clinical = st.session_state.get("last_clinical") or {}
    if clinical:
        with st.expander("Clinical inputs used"):
            st.json(clinical)

    st.caption(f"Model checkpoint: `{result.get('checkpoint', 'n/a')}`")
