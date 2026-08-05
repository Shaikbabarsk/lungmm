"""New Case: register patient (or continue from History) → upload → analyze → save visit."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.ui.components import (
    get_active_patient,
    get_logged_in_doctor,
    get_repo,
    navigate_to,
    render_result_banner,
    require_doctor_id,
    set_active_patient,
    start_fresh_new_case,
)
from src.ui.theme import (
    COL_BTN_PAIR,
    COL_DATE_TIME,
    COL_FIELD,
    COL_PHONE_GENDER,
    SECTION_GAP_HTML,
    page_title,
    section_heading,
)
from src.utils.constants import CLINICAL_FEATURE_NAMES


def _get_predictor():
    if "predictor" not in st.session_state:
        with st.spinner("Loading model checkpoint..."):
            from src.inference.predictor import get_default_predictor

            st.session_state["predictor"] = get_default_predictor()
    return st.session_state["predictor"]


def _render_register_form(repo, doctor_id: str) -> None:
    with st.form("register_patient_form"):
        name_col, _ = st.columns(COL_FIELD)
        with name_col:
            name = st.text_input("Full name", placeholder="Patient full name")
        phone_col, gender_col, _ = st.columns(COL_PHONE_GENDER)
        with phone_col:
            phone = st.text_input("Phone", placeholder="e.g. 9876543210")
        with gender_col:
            gender = st.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"])
        submitted = st.form_submit_button("Create patient", type="primary")
        if submitted:
            try:
                patient = repo.create_patient(
                    name=name, phone=phone, gender=gender, doctor_id=doctor_id
                )
                set_active_patient(patient)
                st.session_state["register_mode"] = False
                navigate_to("New Case")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def render() -> None:
    st.markdown(page_title("New Case"), unsafe_allow_html=True)
    st.caption(
        "Register a new patient here, then run analysis. "
        "For an existing patient, open them from **History** and choose Add new visit."
    )

    repo = get_repo()
    doctor_id = require_doctor_id()
    if not doctor_id:
        st.error("Not signed in.")
        return

    if "register_mode" not in st.session_state:
        st.session_state["register_mode"] = False

    active = get_active_patient()
    # Drop active patient if it belongs to another doctor (stale session)
    if active and repo.get_patient(active["patient_id"], doctor_id=doctor_id) is None:
        st.session_state.pop("active_patient", None)
        active = None

    # ---- Patient identity (no search — History owns lookup) ----
    st.markdown(section_heading("Patient"), unsafe_allow_html=True)

    if active and not st.session_state["register_mode"]:
        phone = active.get("phone") or "—"
        st.success(
            f"Active patient: **{active['name']}** · `{active['patient_id']}` · "
            f"{active['gender']}, phone {phone}"
        )
    else:
        _render_register_form(repo, doctor_id)
        if not get_active_patient():
            return

    active = get_active_patient()
    if not active:
        return

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    # ---- Visit datetime ----
    st.markdown(section_heading("Visit"), unsafe_allow_html=True)
    default_dt = datetime.now().replace(second=0, microsecond=0)
    date_col, time_col, _ = st.columns(COL_DATE_TIME)
    with date_col:
        visit_date = st.date_input("Visit date", value=default_dt.date())
    with time_col:
        visit_time = st.time_input("Visit time", value=default_dt.time())
    visit_at = f"{visit_date.isoformat()} {visit_time.strftime('%H:%M:%S')}"

    st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)

    # ---- Scans + clinical ----
    st.markdown(section_heading("Scans & clinical information"), unsafe_allow_html=True)
    up_l, up_r, _ = st.columns([1.4, 1.4, 1.2])
    with up_l:
        ct_file = st.file_uploader("Upload CT image (required)", type=["jpg", "jpeg", "png"], key="nc_ct")
    with up_r:
        xray_file = st.file_uploader("Upload X-ray image (required)", type=["jpg", "jpeg", "png"], key="nc_xray")

    if ct_file is not None or xray_file is not None:
        prev_l, prev_r, _ = st.columns([1.4, 1.4, 1.2])
        with prev_l:
            if ct_file is not None:
                st.image(ct_file, caption="CT preview", use_container_width=True)
        with prev_r:
            if xray_file is not None:
                st.image(xray_file, caption="X-ray preview", use_container_width=True)

    use_clinical = st.checkbox("Include clinical features & blood report", value=True)
    clinical = {}
    if use_clinical:
        clin_wrap, _ = st.columns([3.9, 1.1])  # ~78% width
        with clin_wrap:
            st.markdown("**Symptoms**")
            s1, s2, s3 = st.columns(3, gap="large")
            with s1:
                clinical["age"] = float(
                    st.number_input("Clinical age", min_value=0, max_value=120, value=55)
                )
            with s2:
                clinical["smoking"] = st.slider("Smoking score (0–1)", 0.0, 1.0, 0.5, 0.05)
            with s3:
                clinical["cough"] = st.slider("Cough (0–1)", 0.0, 1.0, 0.5, 0.05)
            s4, s5, s6 = st.columns(3, gap="large")
            with s4:
                clinical["chest_pain"] = st.slider("Chest pain (0–1)", 0.0, 1.0, 0.5, 0.05)
            with s5:
                clinical["weight_loss"] = st.slider("Weight loss (0–1)", 0.0, 1.0, 0.5, 0.05)
            with s6:
                clinical["shortness_of_breath"] = st.slider(
                    "Shortness of breath (0–1)", 0.0, 1.0, 0.5, 0.05
                )

            st.markdown("**Blood report**")
            b1, b2, b3 = st.columns(3, gap="large")
            with b1:
                clinical["hemoglobin"] = float(
                    st.number_input(
                        "Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, value=13.5, step=0.1
                    )
                )
            with b2:
                clinical["wbc"] = float(
                    st.number_input(
                        "WBC (×10³/µL)", min_value=1.0, max_value=40.0, value=7.5, step=0.1
                    )
                )
            with b3:
                clinical["platelets"] = float(
                    st.number_input(
                        "Platelets (×10³/µL)",
                        min_value=50.0,
                        max_value=600.0,
                        value=250.0,
                        step=5.0,
                    )
                )
            b4, b5, b6 = st.columns(3, gap="large")
            with b4:
                clinical["neutrophils_pct"] = float(
                    st.number_input(
                        "Neutrophils (%)", min_value=0.0, max_value=100.0, value=55.0, step=0.5
                    )
                )
            with b5:
                clinical["lymphocytes_pct"] = float(
                    st.number_input(
                        "Lymphocytes (%)", min_value=0.0, max_value=100.0, value=30.0, step=0.5
                    )
                )
            with b6:
                clinical["crp"] = float(
                    st.number_input("CRP (mg/L)", min_value=0.0, max_value=200.0, value=3.0, step=0.1)
                )
            b7, _, _ = st.columns(3, gap="large")
            with b7:
                clinical["cea"] = float(
                    st.number_input("CEA (ng/mL)", min_value=0.0, max_value=100.0, value=2.0, step=0.1)
                )
        assert set(clinical) == set(CLINICAL_FEATURE_NAMES)

    scans_ready = ct_file is not None and xray_file is not None
    analyze_col, _ = st.columns([0.95, 3.05])
    with analyze_col:
        analyze = st.button(
            "Analyze & save visit",
            key="nc_analyze_save",
            type="primary",
            disabled=not scans_ready,
            use_container_width=True,
        )
    if analyze and scans_ready:
        try:
            predictor = _get_predictor()
            with st.spinner("Running analysis and saving visit..."):
                result = predictor.predict(
                    ct_file,
                    xray_source=xray_file,
                    clinical=clinical if use_clinical else None,
                )
                ct_bytes = ct_file.getvalue()
                xray_bytes = xray_file.getvalue()
                doctor = get_logged_in_doctor() or {}
                visit = repo.add_visit(
                    active["patient_id"],
                    doctor_id=doctor.get("doctor_id"),
                    visit_at=visit_at,
                    clinical=clinical if use_clinical else {},
                    ct_bytes=ct_bytes,
                    ct_name=ct_file.name,
                    xray_bytes=xray_bytes,
                    xray_name=xray_file.name,
                    result=result,
                )
            st.session_state["last_result"] = result
            st.session_state["last_visit_id"] = visit["visit_id"]
            st.session_state["last_saved_patient_id"] = active["patient_id"]
            st.rerun()
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.caption("Train a model first: `python scripts/train.py --epochs 3 --no-pretrained`")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Unexpected error: {exc}")

    # After a successful save — result + where to go next
    if st.session_state.get("last_visit_id") and st.session_state.get("last_result"):
        st.markdown(SECTION_GAP_HTML, unsafe_allow_html=True)
        st.markdown(section_heading("Prediction result"), unsafe_allow_html=True)
        st.caption(f"Visit saved · `{st.session_state['last_visit_id']}`")
        render_result_banner(st.session_state["last_result"])
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        a, b, _ = st.columns(COL_BTN_PAIR)
        with a:
            if st.button(
                "Register new case",
                key="nc_register_new_case",
                type="primary",
                use_container_width=True,
            ):
                start_fresh_new_case()
                st.rerun()
        with b:
            if st.button("Open History", key="nc_open_history_after_save", use_container_width=True):
                navigate_to("History")
                st.rerun()
