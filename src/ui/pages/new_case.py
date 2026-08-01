"""New Case: find/register patient → upload → analyze → save visit."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.ui.components import (
    get_active_patient,
    get_repo,
    render_result_banner,
    render_top_bar,
    set_active_patient,
    show_disclaimer,
)
from src.utils.constants import CLINICAL_FEATURE_NAMES


def _get_predictor():
    if "predictor" not in st.session_state:
        with st.spinner("Loading model checkpoint..."):
            from src.inference.predictor import get_default_predictor

            st.session_state["predictor"] = get_default_predictor()
    return st.session_state["predictor"]


def render() -> None:
    render_top_bar()
    st.title("New Case")
    st.caption("Find an existing patient or register a new one, then run multimodal analysis.")
    show_disclaimer()

    repo = get_repo()
    if "register_mode" not in st.session_state:
        st.session_state["register_mode"] = False

    # ---- Patient identity ----
    st.markdown("### Patient")
    hdr_l, hdr_r = st.columns([3, 2])
    with hdr_r:
        if not st.session_state["register_mode"]:
            if st.button("Register new patient", type="primary", use_container_width=True):
                st.session_state["register_mode"] = True
                st.rerun()
        else:
            if st.button("Back to search", use_container_width=True):
                st.session_state["register_mode"] = False
                st.rerun()

    if st.session_state["register_mode"]:
        with st.form("register_patient_form"):
            name = st.text_input("Full name", placeholder="Patient full name")
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age", min_value=0, max_value=120, value=55)
            with c2:
                gender = st.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"])
            submitted = st.form_submit_button("Create patient", type="primary")
            if submitted:
                try:
                    patient = repo.create_patient(name=name, age=int(age), gender=gender)
                    set_active_patient(patient)
                    st.session_state["register_mode"] = False
                    st.success(f"Registered **{patient['name']}** — ID `{patient['patient_id']}`")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    else:
        q = st.text_input("Search by Patient ID or name", placeholder="e.g. LMM-… or patient name")
        matches = repo.find_patients(q, limit=20) if q.strip() else repo.find_patients(limit=10)
        if matches:
            labels = {
                f"{m['name']} ({m['patient_id']})": m["patient_id"] for m in matches
            }
            choice = st.selectbox("Select patient", list(labels.keys()))
            if st.button("Use selected patient"):
                set_active_patient(repo.get_patient(labels[choice]))
                st.rerun()
        elif q.strip():
            st.warning("No matches. Click **Register new patient** to create one.")

    active = get_active_patient()
    if not active:
        st.info("Select or register a patient to continue with scans and analysis.")
        return

    st.success(f"Active patient: **{active['name']}** · `{active['patient_id']}` · {active['gender']}, age {active['age']}")

    # ---- Visit datetime ----
    st.markdown("### Visit")
    default_dt = datetime.now().replace(second=0, microsecond=0)
    visit_date = st.date_input("Visit date", value=default_dt.date())
    visit_time = st.time_input("Visit time", value=default_dt.time())
    visit_at = f"{visit_date.isoformat()} {visit_time.strftime('%H:%M:%S')}"

    # ---- Scans + clinical ----
    st.markdown("### Scans & clinical information")
    ct_file = st.file_uploader("Upload CT image (required)", type=["jpg", "jpeg", "png"], key="nc_ct")
    xray_file = st.file_uploader("Upload X-ray image (optional)", type=["jpg", "jpeg", "png"], key="nc_xray")

    use_clinical = st.checkbox("Include clinical features", value=True)
    clinical = {}
    if use_clinical:
        c1, c2 = st.columns(2)
        with c1:
            clinical["age"] = float(
                st.number_input("Clinical age", min_value=0, max_value=120, value=int(active["age"]))
            )
            clinical["smoking"] = st.slider("Smoking score (0–1)", 0.0, 1.0, 0.3, 0.05)
            clinical["cough"] = st.slider("Cough (0–1)", 0.0, 1.0, 0.3, 0.05)
        with c2:
            clinical["chest_pain"] = st.slider("Chest pain (0–1)", 0.0, 1.0, 0.2, 0.05)
            clinical["weight_loss"] = st.slider("Weight loss (0–1)", 0.0, 1.0, 0.2, 0.05)
            clinical["shortness_of_breath"] = st.slider("Shortness of breath (0–1)", 0.0, 1.0, 0.2, 0.05)
        assert set(clinical) == set(CLINICAL_FEATURE_NAMES)

    if ct_file is not None:
        st.image(ct_file, caption="CT preview", use_container_width=True)

    analyze = st.button("Analyze & save visit", type="primary", disabled=ct_file is None)
    if analyze and ct_file is not None:
        try:
            predictor = _get_predictor()
            with st.spinner("Running analysis and saving visit..."):
                result = predictor.predict(
                    ct_file,
                    xray_source=xray_file,
                    clinical=clinical if use_clinical else None,
                )
                ct_bytes = ct_file.getvalue()
                xray_bytes = xray_file.getvalue() if xray_file else None
                visit = repo.add_visit(
                    active["patient_id"],
                    visit_at=visit_at,
                    clinical=clinical if use_clinical else {},
                    ct_bytes=ct_bytes,
                    ct_name=ct_file.name,
                    xray_bytes=xray_bytes,
                    xray_name=xray_file.name if xray_file else "xray.png",
                    result=result,
                )
            st.session_state["last_result"] = result
            st.session_state["last_visit_id"] = visit["visit_id"]
            st.success(f"Visit saved: `{visit['visit_id']}`")
            render_result_banner(result)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.caption("Train a model first: `python scripts/train.py --epochs 3 --no-pretrained`")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Unexpected error: {exc}")
