"""Patient detail: demographics + visit timeline + add new visit."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.components import (
    get_repo,
    navigate_to,
    render_result_banner,
    render_top_bar,
    set_active_patient,
    show_disclaimer,
)
from src.utils.paths import resolve_path


def render() -> None:
    render_top_bar()
    st.title("Patient Detail")
    show_disclaimer()

    patient_id = st.session_state.get("detail_patient_id")
    if not patient_id:
        st.warning("No patient selected. Open one from **History** or **Dashboard**.")
        if st.button("Go to History"):
            navigate_to("History")
            st.rerun()
        return

    repo = get_repo()
    patient = repo.get_patient(patient_id)
    if patient is None:
        st.error(f"Patient not found: {patient_id}")
        return

    st.markdown(f"## {patient['name']}")
    st.write(
        f"**Patient ID:** `{patient['patient_id']}` · "
        f"**Age:** {patient['age']} · **Gender:** {patient['gender']}"
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Add new visit", type="primary", use_container_width=True):
            set_active_patient(patient)
            st.session_state["register_mode"] = False
            navigate_to("New Case")
            st.rerun()
    with c2:
        if st.button("Back to History", use_container_width=True):
            navigate_to("History")
            st.rerun()

    visits = repo.list_visits(patient_id)
    st.markdown(f"### Visits ({len(visits)})")
    if not visits:
        st.info("No visits yet. Click **Add new visit**.")
        return

    labels = {
        f"{v['visit_at']} · {v.get('label') or 'pending'} · {v['visit_id']}": v["visit_id"]
        for v in visits
    }
    choice = st.selectbox("Select visit", list(labels.keys()))
    visit = repo.get_visit(labels[choice])
    if not visit:
        return

    st.markdown(f"#### Visit `{visit['visit_id']}`")
    st.write(f"**When:** {visit['visit_at']}")

    img_cols = st.columns(2)
    with img_cols[0]:
        if visit.get("ct_path"):
            path = resolve_path(visit["ct_path"])
            if path.exists():
                st.image(str(path), caption="CT", use_container_width=True)
            else:
                st.caption(f"CT path missing: {visit['ct_path']}")
    with img_cols[1]:
        if visit.get("xray_path"):
            path = resolve_path(visit["xray_path"])
            if path.exists():
                st.image(str(path), caption="X-ray", use_container_width=True)
            else:
                st.caption("X-ray file missing on disk.")
        else:
            st.caption("No X-ray for this visit (CT-primary).")

    result = {
        "label": (visit.get("label") or "").capitalize() if visit.get("label") != "normal" else "Normal",
        "label_key": visit.get("label"),
        "confidence": visit.get("confidence") or 0.0,
        "confidence_pct": round(float(visit.get("confidence") or 0.0) * 100.0, 1),
        "probs": visit.get("probs") or {},
        "banner": visit.get("banner") or "Result",
        "tone": (
            "danger"
            if visit.get("label") == "malignant"
            else "warning"
            if visit.get("label") == "benign"
            else "success"
        ),
        "uncertain": visit.get("uncertain"),
        "confidence_threshold": 0.5,
    }
    render_result_banner(result)

    with st.expander("Clinical inputs"):
        st.json(visit.get("clinical") or {})
    if visit.get("checkpoint"):
        st.caption(f"Model checkpoint: `{visit['checkpoint']}`")
