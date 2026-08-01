"""Dashboard: welcome doctor + summary cards."""

from __future__ import annotations

import streamlit as st

from src.ui.components import get_doctor_profile, get_repo, navigate_to, render_top_bar, show_disclaimer


def render() -> None:
    render_top_bar()
    profile = get_doctor_profile()
    st.title(f"Welcome, {profile['name']}")
    st.caption("Academic decision-support dashboard — not a hospital EMR.")
    show_disclaimer()

    repo = get_repo()
    stats = repo.stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total patients", stats["patients"])
    c2.metric("Total visits", stats["visits"])
    c3.metric("Visits today", stats["visits_today"])
    c4.metric("Malignant flags", stats["malignant_flags"])

    st.markdown("### Quick actions")
    a, b = st.columns(2)
    with a:
        if st.button("New Case", type="primary", use_container_width=True):
            navigate_to("New Case")
            st.rerun()
    with b:
        if st.button("Open History", use_container_width=True):
            navigate_to("History")
            st.rerun()

    recent = repo.find_patients(limit=5)
    st.markdown("### Recent patients")
    if not recent:
        st.info("No patients yet. Go to **New Case** and click **Register new patient**.")
        return
    for p in recent:
        cols = st.columns([3, 2, 2, 1])
        cols[0].write(f"**{p['name']}**  \n`{p['patient_id']}`")
        cols[1].write(p.get("last_visit_at") or "No visits")
        cols[2].write(p.get("last_label") or "—")
        if cols[3].button("View", key=f"dash_{p['patient_id']}"):
            st.session_state["detail_patient_id"] = p["patient_id"]
            navigate_to("Patient Detail")
            st.rerun()
