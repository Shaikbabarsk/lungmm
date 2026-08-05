"""History: patient table with search, CSV download, and row actions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import (
    get_repo,
    navigate_to,
    require_doctor_id,
    result_badge,
    set_active_patient,
    start_fresh_new_case,
)
from src.ui.theme import SECTION_GAP_HTML, page_title, section_heading

_TABLE_COLS = [1.5, 1.55, 0.55, 0.85, 0.55, 1.35, 1.0, 1.25]

# Placeholder shown in the search box (label is hidden).
SEARCH_PLACEHOLDER = "Search by Name, Patient ID or Visit Date"


def _patients_csv(patients: list[dict]) -> bytes:
    rows = [
        {
            "Name": p["name"],
            "Patient ID": p["patient_id"],
            "Age": p.get("age") if p.get("age") is not None else "",
            "Phone": p.get("phone") or "",
            "Gender": p.get("gender"),
            "Visits": p.get("visit_count") or 0,
            "Last visit": p.get("last_visit_at") or "",
            "Latest result": result_badge(p.get("last_label")),
            "Confidence": (
                f"{float(p['last_confidence']) * 100:.1f}%"
                if p.get("last_confidence") is not None
                else ""
            ),
        }
        for p in patients
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _render_edit_form(repo, patient: dict, doctor_id: str) -> None:
    st.markdown(section_heading("Edit patient"), unsafe_allow_html=True)
    with st.form(f"edit_patient_{patient['patient_id']}"):
        name_col, phone_col, gender_col = st.columns([2.2, 1.2, 1.1])
        with name_col:
            name = st.text_input("Full name", value=patient["name"])
        with phone_col:
            phone = st.text_input("Phone", value=patient.get("phone") or "")
        with gender_col:
            genders = ["Female", "Male", "Other", "Prefer not to say"]
            current = patient.get("gender") or "Other"
            idx = genders.index(current) if current in genders else 0
            gender = st.selectbox("Gender", genders, index=idx)
        save, cancel, _ = st.columns([1, 1, 3])
        with save:
            submitted = st.form_submit_button("Save", type="primary", use_container_width=True)
        with cancel:
            cancelled = st.form_submit_button("Cancel", use_container_width=True)
        if cancelled:
            st.session_state.pop("edit_patient_id", None)
            st.rerun()
        if submitted:
            try:
                repo.update_patient(
                    patient["patient_id"],
                    doctor_id=doctor_id,
                    name=name,
                    phone=phone,
                    gender=gender,
                )
                st.session_state.pop("edit_patient_id", None)
                st.success("Patient updated.")
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))


def _render_row_actions(pid: str, repo, doctor_id: str) -> None:
    """Session-safe icon buttons (no full-page reload / logout)."""
    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button(
            "",
            key=f"hist_view_{pid}",
            help="View patient",
            type="tertiary",
            icon=":material/visibility:",
        ):
            st.session_state["detail_patient_id"] = pid
            navigate_to("Patient Details")
            st.rerun()
    with a2:
        if st.button(
            "",
            key=f"hist_edit_{pid}",
            help="Edit patient",
            type="tertiary",
            icon=":material/edit:",
        ):
            st.session_state["edit_patient_id"] = pid
            st.rerun()
    with a3:
        if st.button(
            "",
            key=f"hist_add_{pid}",
            help="Add new visit",
            type="tertiary",
            icon=":material/add:",
        ):
            full = repo.get_patient(pid, doctor_id=doctor_id)
            if full:
                set_active_patient(full)
                st.session_state["register_mode"] = False
                navigate_to("New Case")
                st.rerun()


def render() -> None:
    st.markdown(page_title("History"), unsafe_allow_html=True)
    st.caption("Your patients only — records are private to your doctor account.")

    repo = get_repo()
    doctor_id = require_doctor_id()
    if not doctor_id:
        st.error("Not signed in.")
        return

    # Search field + clickable icon | Register (same width as Download)
    search_col, reg_col = st.columns([3.2, 1.0], vertical_alignment="bottom")
    with search_col:
        st.markdown('<span class="lungmm-search-anchor"></span>', unsafe_allow_html=True)
        with st.form("history_search_form", border=False, enter_to_submit=True):
            field_col, icon_col = st.columns([20, 1.15], vertical_alignment="bottom")
            with field_col:
                query = st.text_input(
                    "Search",
                    placeholder=SEARCH_PLACEHOLDER,
                    label_visibility="collapsed",
                    key="history_search_input",
                )
            with icon_col:
                st.form_submit_button(
                    "",
                    type="tertiary",
                    icon=":material/search:",
                    help="Search",
                )
    with reg_col:
        if st.button("Register new patient", type="primary", use_container_width=True):
            start_fresh_new_case()
            st.rerun()

    patients = repo.find_patients(query or "", doctor_id=doctor_id, limit=100)

    if not patients:
        st.info("No patients found.")
        return

    edit_id = st.session_state.get("edit_patient_id")
    if edit_id:
        patient = repo.get_patient(edit_id, doctor_id=doctor_id)
        if patient:
            _render_edit_form(repo, patient, doctor_id)
            st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    st.markdown(section_heading("Patients"), unsafe_allow_html=True)

    h = st.columns(_TABLE_COLS)
    for col, label in zip(
        h,
        ["Name", "Patient ID", "Age", "Gender", "Visits", "Last visit", "Latest result", "Actions"],
        strict=True,
    ):
        col.markdown(f"**{label}**")

    for p in patients:
        pid = p["patient_id"]
        cols = st.columns(_TABLE_COLS)
        cols[0].write(p["name"])
        cols[1].write(f"`{pid}`")
        cols[2].write(str(p.get("age") if p.get("age") is not None else "—"))
        cols[3].write(p.get("gender") or "—")
        cols[4].write(str(p.get("visit_count") or 0))
        cols[5].write(p.get("last_visit_at") or "—")
        cols[6].write(result_badge(p.get("last_label")))
        with cols[7]:
            _render_row_actions(pid, repo, doctor_id)

    st.markdown("<div style='height:2rem;'></div>", unsafe_allow_html=True)
    _, dl_col = st.columns([3.2, 1.0])
    with dl_col:
        st.download_button(
            label="Download CSV",
            data=_patients_csv(patients),
            file_name="lungmm_patients_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
