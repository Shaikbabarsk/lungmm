"""Dashboard: welcome doctor + summary cards."""

from __future__ import annotations

import streamlit as st

from src.ui.components import (
    get_doctor_profile,
    get_repo,
    navigate_to,
    require_doctor_id,
    result_badge,
    start_fresh_new_case,
)
from src.ui.theme import COL_QUICK, SECTION_GAP_HTML, page_title, section_heading


def render() -> None:
    profile = get_doctor_profile()
    doctor_id = require_doctor_id()
    repo = get_repo()
    stats = repo.stats(doctor_id=doctor_id or "")

    # --- 1. Welcome + summary ---
    st.markdown(page_title(f"Welcome, {profile['name']}"), unsafe_allow_html=True)
    st.caption("Your private clinic records — not shared with other doctor accounts.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total patients", stats["patients"])
    c2.metric("Total visits", stats["visits"])
    c3.metric("Visits today", stats["visits_today"])
    c4.metric("Malignant flags", stats["malignant_flags"])

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    # --- 2. Recent patients ---
    recent = repo.find_patients(doctor_id=doctor_id or "", limit=5)
    st.markdown(section_heading("Recent patients"), unsafe_allow_html=True)
    if not recent:
        st.info("No patients yet. Go to **New Case** to register a patient.")
    else:
        for p in recent:
            cols = st.columns([2.2, 1.5, 1.0, 0.8, 0.5])
            cols[0].write(f"**{p['name']}**  \n`{p['patient_id']}`")
            cols[1].write(p.get("last_visit_at") or "No visits")
            cols[2].write(result_badge(p.get("last_label")))
            if cols[3].button("View", key=f"dash_{p['patient_id']}", use_container_width=True):
                st.session_state["detail_patient_id"] = p["patient_id"]
                navigate_to("Patient Details")
                st.rerun()

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    # --- 3. Quick actions (bottom, left-aligned) ---
    st.markdown(section_heading("Quick actions"), unsafe_allow_html=True)
    a, b, _ = st.columns(COL_QUICK)
    with a:
        if st.button("New Case", type="primary", use_container_width=True):
            start_fresh_new_case()
            st.rerun()
    with b:
        if st.button("Open History", use_container_width=True):
            navigate_to("History")
            st.rerun()
