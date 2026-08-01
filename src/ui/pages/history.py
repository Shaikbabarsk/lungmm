"""History: patient table with search; open detail on row action."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import (
    get_repo,
    navigate_to,
    render_top_bar,
    result_badge,
    show_disclaimer,
)


def render() -> None:
    render_top_bar()
    st.title("History")
    st.caption("Review patients and past multimodal analyses.")
    show_disclaimer()

    repo = get_repo()

    top_l, top_r = st.columns([3, 1])
    with top_r:
        if st.button("Register new patient", type="primary", use_container_width=True):
            st.session_state["register_mode"] = True
            navigate_to("New Case")
            st.rerun()

    query = st.text_input(
        "Search",
        placeholder="Search by name, Patient ID, or visit date (YYYY-MM-DD)…",
    )
    patients = repo.find_patients(query, limit=100)

    if not patients:
        st.info("No patients found.")
        return

    rows = []
    for p in patients:
        conf = p.get("last_confidence")
        rows.append(
            {
                "Name": p["name"],
                "Patient ID": p["patient_id"],
                "Age": p.get("age"),
                "Gender": p.get("gender"),
                "Visits": p.get("visit_count") or 0,
                "Last visit": p.get("last_visit_at") or "—",
                "Latest result": result_badge(p.get("last_label")),
                "Confidence": f"{float(conf)*100:.1f}%" if conf is not None else "—",
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Open patient detail")
    options = {f"{p['name']} ({p['patient_id']})": p["patient_id"] for p in patients}
    selected = st.selectbox("Choose a patient row", list(options.keys()))
    if st.button("View detailed info", type="primary"):
        st.session_state["detail_patient_id"] = options[selected]
        navigate_to("Patient Detail")
        st.rerun()
