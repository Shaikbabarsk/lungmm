    """Detection page: upload CT + X-ray (+ optional clinical) and run analysis."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.inference import Predictor
from src.ui.components import render_result_banner
from src.ui.theme import COL_BTN, page_title, section_heading
from src.utils.constants import CLINICAL_FEATURE_NAMES


def _get_predictor() -> Predictor:
    if "predictor" not in st.session_state:
        with st.spinner("Loading model checkpoint..."):
            from src.inference.predictor import get_default_predictor

            st.session_state["predictor"] = get_default_predictor()
    return st.session_state["predictor"]


def render() -> None:
    st.markdown(page_title("Scan multimodal images"), unsafe_allow_html=True)
    st.caption("Upload CT and X-ray images to analyze lung condition. Clinical fields are optional.")

    up_l, up_r, _ = st.columns([1.4, 1.4, 1.2])
    with up_l:
        ct_file = st.file_uploader(
            "Upload CT image (required)",
            type=["jpg", "jpeg", "png"],
            key="ct_uploader",
        )
    with up_r:
        xray_file = st.file_uploader(
            "Upload X-ray image (required)",
            type=["jpg", "jpeg", "png"],
            key="xray_uploader",
        )

    if ct_file is not None or xray_file is not None:
        prev_l, prev_r, _ = st.columns([1.4, 1.4, 1.2])
        with prev_l:
            if ct_file is not None:
                st.image(ct_file, caption="CT preview", use_container_width=True)
        with prev_r:
            if xray_file is not None:
                st.image(xray_file, caption="X-ray preview", use_container_width=True)

    st.markdown(section_heading("Clinical information (optional)"), unsafe_allow_html=True)
    clin_wrap, _ = st.columns([3.9, 1.1])  # ~78% width
    with clin_wrap:
        st.markdown("**Symptoms**")
        s1, s2, s3 = st.columns(3, gap="large")
        with s1:
            age = st.number_input("Age", min_value=0, max_value=120, value=55, step=1)
        with s2:
            smoking = st.slider("Smoking score (0–1)", 0.0, 1.0, 0.3, 0.05)
        with s3:
            cough = st.slider("Cough (0–1)", 0.0, 1.0, 0.3, 0.05)
        s4, s5, s6 = st.columns(3, gap="large")
        with s4:
            chest_pain = st.slider("Chest pain (0–1)", 0.0, 1.0, 0.2, 0.05)
        with s5:
            weight_loss = st.slider("Weight loss (0–1)", 0.0, 1.0, 0.2, 0.05)
        with s6:
            sob = st.slider("Shortness of breath (0–1)", 0.0, 1.0, 0.2, 0.05)

        st.markdown("**Blood report**")
        b1, b2, b3 = st.columns(3, gap="large")
        with b1:
            hemoglobin = st.number_input(
                "Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, value=13.5, step=0.1
            )
        with b2:
            wbc = st.number_input("WBC (×10³/µL)", min_value=1.0, max_value=40.0, value=7.5, step=0.1)
        with b3:
            platelets = st.number_input(
                "Platelets (×10³/µL)", min_value=50.0, max_value=600.0, value=250.0, step=5.0
            )
        b4, b5, b6 = st.columns(3, gap="large")
        with b4:
            neutrophils_pct = st.number_input(
                "Neutrophils (%)", min_value=0.0, max_value=100.0, value=55.0, step=0.5
            )
        with b5:
            lymphocytes_pct = st.number_input(
                "Lymphocytes (%)", min_value=0.0, max_value=100.0, value=30.0, step=0.5
            )
        with b6:
            crp = st.number_input("CRP (mg/L)", min_value=0.0, max_value=200.0, value=3.0, step=0.1)
        b7, _, _ = st.columns(3, gap="large")
        with b7:
            cea = st.number_input("CEA (ng/mL)", min_value=0.0, max_value=100.0, value=2.0, step=0.1)

    clinical = {
        "age": float(age),
        "smoking": smoking,
        "cough": cough,
        "chest_pain": chest_pain,
        "weight_loss": weight_loss,
        "shortness_of_breath": sob,
        "wbc": float(wbc),
        "hemoglobin": float(hemoglobin),
        "platelets": float(platelets),
        "neutrophils_pct": float(neutrophils_pct),
        "lymphocytes_pct": float(lymphocytes_pct),
        "crp": float(crp),
        "cea": float(cea),
    }
    assert set(clinical) == set(CLINICAL_FEATURE_NAMES)

    scans_ready = ct_file is not None and xray_file is not None
    analyze_col, _ = st.columns(COL_BTN)
    with analyze_col:
        analyze = st.button(
            "Analyze", type="primary", disabled=not scans_ready, use_container_width=True
        )

    if analyze and scans_ready:
        try:
            predictor = _get_predictor()
            with st.spinner("Running multimodal analysis..."):
                result = predictor.predict(
                    ct_file,
                    xray_source=xray_file,
                    clinical=clinical,
                )
            st.session_state["last_result"] = result
            st.session_state["last_ct_bytes"] = ct_file.getvalue()
            st.session_state["last_xray_bytes"] = xray_file.getvalue()
            st.session_state["last_clinical"] = clinical
            st.success("Analysis complete — open **Patient Report** in the sidebar.")
            render_result_banner(result)
        except FileNotFoundError as exc:
            st.error(str(exc))
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 — show friendly UI error
            st.error(f"Unexpected error during analysis: {exc}")
