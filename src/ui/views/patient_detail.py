"""Patient details: demographics + clinical + visit timeline + scans."""

from __future__ import annotations

import streamlit as st

from src.ui.components import (
    get_repo,
    navigate_to,
    render_result_banner,
    require_doctor_id,
    result_badge,
    set_active_patient,
)
from src.ui.theme import (
    COL_BTN,
    COL_BTN_PAIR,
    SECTION_GAP_HTML,
    page_title,
    section_heading,
)
from src.utils.constants import CLINICAL_FEATURE_NAMES
from src.utils.paths import resolve_path

_VISIT_COLS = [1.8, 1.8, 1.0, 0.9, 0.7]

_CLINICAL_LABELS = {
    "age": "Age",
    "smoking": "Smoking",
    "cough": "Cough",
    "chest_pain": "Chest pain",
    "weight_loss": "Weight loss",
    "shortness_of_breath": "Shortness of breath",
    "hemoglobin": "Hemoglobin (g/dL)",
    "wbc": "WBC (×10³/µL)",
    "platelets": "Platelets (×10³/µL)",
    "neutrophils_pct": "Neutrophils (%)",
    "lymphocytes_pct": "Lymphocytes (%)",
    "crp": "CRP (mg/L)",
    "cea": "CEA (ng/mL)",
}

# Display order: symptoms, then blood labs with hemoglobin first
_CLINICAL_DISPLAY_ORDER: tuple[str, ...] = (
    "age",
    "smoking",
    "cough",
    "chest_pain",
    "weight_loss",
    "shortness_of_breath",
    "hemoglobin",
    "wbc",
    "platelets",
    "neutrophils_pct",
    "lymphocytes_pct",
    "crp",
    "cea",
)


def _visit_result(visit: dict) -> dict:
    from src.inference.postprocess import outcomes_from_visit

    return outcomes_from_visit(
        label=visit.get("label"),
        probs=visit.get("probs") or {},
        confidence=visit.get("confidence"),
        banner=visit.get("banner"),
        uncertain=visit.get("uncertain"),
        checkpoint=visit.get("checkpoint"),
    )


def _clinical_items(clinical: dict) -> list[tuple[str, str]]:
    """Ordered clinical rows for display."""
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for key in _CLINICAL_DISPLAY_ORDER:
        if key in clinical:
            label = _CLINICAL_LABELS.get(key, key.replace("_", " ").capitalize())
            items.append((label, str(clinical[key])))
            seen.add(key)
    for key in CLINICAL_FEATURE_NAMES:
        if key in clinical and key not in seen:
            label = _CLINICAL_LABELS.get(key, key.replace("_", " ").capitalize())
            items.append((label, str(clinical[key])))
            seen.add(key)
    for key, value in clinical.items():
        if key in seen:
            continue
        label = _CLINICAL_LABELS.get(key, key.replace("_", " ").capitalize())
        items.append((label, str(value)))
    return items


@st.dialog("Scan preview")
def _scan_dialog(title: str, path_str: str) -> None:
    st.caption(title)
    st.image(path_str, use_container_width=True)


def _render_scan_tile(label: str, path_key: str, visit: dict, key_prefix: str) -> None:
    rel = visit.get(path_key)
    if not rel:
        st.caption(f"No {label} for this visit." if label != "CT" else "No CT on file.")
        return
    path = resolve_path(rel)
    if not path.exists():
        st.caption(f"{label} file missing on disk.")
        return
    # Invisible button overlays the image (Streamlit images are not clickable).
    st.markdown('<span class="lungmm-scan-tile"></span>', unsafe_allow_html=True)
    st.image(str(path), caption=label, use_container_width=True)
    if st.button(
        f"Open {label}",
        key=f"{key_prefix}_{path_key}",
        type="tertiary",
        help=f"Open {label}",
        use_container_width=True,
    ):
        _scan_dialog(label, str(path))


def _render_clinical(clinical: dict | None) -> None:
    items = _clinical_items(clinical) if clinical else []
    if items:
        cols = st.columns(3)
        for i, (label, value) in enumerate(items):
            cols[i % 3].write(f"**{label}**  \n{value}")
    else:
        st.caption("No clinical inputs recorded for this visit.")


def _render_visit_detail(visit: dict) -> None:
    st.markdown(section_heading("Scans & clinical information"), unsafe_allow_html=True)
    _render_clinical(visit.get("clinical") or {})

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    # Equal-width scan columns, top-aligned (CSS fixes image frame height)
    img_cols = st.columns([1.2, 1.2, 1.6], vertical_alignment="top")
    with img_cols[0]:
        _render_scan_tile("CT", "ct_path", visit, visit["visit_id"])
    with img_cols[1]:
        _render_scan_tile("X-ray", "xray_path", visit, visit["visit_id"])

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)
    st.markdown(section_heading("Prediction result"), unsafe_allow_html=True)
    render_result_banner(_visit_result(visit))


def render() -> None:
    st.markdown(page_title("Patient Details"), unsafe_allow_html=True)
    st.caption("Demographics, clinical inputs, and visit history for the selected patient.")

    patient_id = st.session_state.get("detail_patient_id")
    if not patient_id:
        st.warning("No patient selected. Open one from **History** or **Dashboard**.")
        btn_col, _ = st.columns(COL_BTN)
        with btn_col:
            if st.button("Go to History", use_container_width=True):
                navigate_to("History")
                st.rerun()
        return

    repo = get_repo()
    doctor_id = require_doctor_id()
    if not doctor_id:
        st.error("Not signed in.")
        return

    patient = repo.get_patient(patient_id, doctor_id=doctor_id)
    if patient is None:
        st.error("Patient not found or not accessible on this account.")
        return

    visits = repo.list_visits(patient_id, doctor_id=doctor_id)  # newest first
    visit_ids = {v["visit_id"] for v in visits}
    sel_key = f"detail_visit_{patient_id}"
    latest_key = f"detail_visit_newest_{patient_id}"
    if visits:
        newest = visits[0]["visit_id"]
        selected = st.session_state.get(sel_key)
        # Default / refresh to most recent when nothing selected or a newer visit appears
        if selected not in visit_ids or st.session_state.get(latest_key) != newest:
            st.session_state[sel_key] = newest
        st.session_state[latest_key] = newest

    # --- Patient ---
    st.markdown(section_heading("Patient"), unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns([1.2, 1.5, 0.9, 1.1])
    d1.write(f"**Name**  \n{patient.get('name') or '—'}")
    d2.write(f"**Patient ID**  \n`{patient['patient_id']}`")
    d3.write(f"**Gender**  \n{patient.get('gender') or '—'}")
    d4.write(f"**Phone**  \n{patient.get('phone') or '—'}")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    c1, c2, _ = st.columns(COL_BTN_PAIR)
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

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    # --- Visits list ---
    st.markdown(section_heading(f"Visits ({len(visits)})"), unsafe_allow_html=True)
    if not visits:
        st.info("No visits yet. Click **Add new visit**.")
        return

    header = st.columns(_VISIT_COLS)
    for col, label in zip(
        header, ["Visit ID", "Visit date", "Result", "Confidence", "Actions"], strict=True
    ):
        col.markdown(f"**{label}**")

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    for i, v in enumerate(visits):
        if i:
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        vid = v["visit_id"]
        cols = st.columns(_VISIT_COLS)
        cols[0].write(f"`{vid}`")
        cols[1].write(v.get("visit_at") or "—")
        cols[2].write(result_badge(v.get("label")))
        conf = v.get("confidence")
        cols[3].write(f"{float(conf) * 100:.1f}%" if conf is not None else "—")
        with cols[4]:
            if st.session_state[sel_key] == vid:
                st.caption("Viewing")
            elif st.button("View", key=f"detail_open_{vid}", use_container_width=True):
                st.session_state[sel_key] = vid
                st.rerun()

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    visit = repo.get_visit(st.session_state[sel_key], doctor_id=doctor_id)
    if visit:
        _render_visit_detail(visit)
