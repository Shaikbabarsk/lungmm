"""Detection page: upload CT (+ optional X-ray/clinical) and run analysis."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.inference import Predictor
from src.ui.components import render_result_banner, show_disclaimer
from src.utils.constants import CLINICAL_FEATURE_NAMES


def _get_predictor() -> Predictor:
    if "predictor" not in st.session_state:
        with st.spinner("Loading model checkpoint..."):
            from src.inference.predictor import get_default_predictor

            st.session_state["predictor"] = get_default_predictor()
    return st.session_state["predictor"]


def render() -> None:
    st.title("Lung Cancer Detection Using Multimodalities")
    st.subheader("Scan multimodal images")
    show_disclaimer()
    st.info("Upload a CT image to analyze lung condition. X-ray and clinical fields are optional.")

    ct_file = st.file_uploader(
        "Upload CT image (required)",
        type=["jpg", "jpeg", "png"],
        key="ct_uploader",
    )
    xray_file = st.file_uploader(
        "Upload X-ray image (optional)",
        type=["jpg", "jpeg", "png"],
        key="xray_uploader",
    )

    st.markdown("#### Clinical information (optional)")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=0, max_value=120, value=55, step=1)
        smoking = st.slider("Smoking score (0–1)", 0.0, 1.0, 0.3, 0.05)
        cough = st.slider("Cough (0–1)", 0.0, 1.0, 0.3, 0.05)
    with c2:
        chest_pain = st.slider("Chest pain (0–1)", 0.0, 1.0, 0.2, 0.05)
        weight_loss = st.slider("Weight loss (0–1)", 0.0, 1.0, 0.2, 0.05)
        sob = st.slider("Shortness of breath (0–1)", 0.0, 1.0, 0.2, 0.05)

    clinical = {
        "age": age,
        "smoking": smoking,
        "cough": cough,
        "chest_pain": chest_pain,
        "weight_loss": weight_loss,
        "shortness_of_breath": sob,
    }
    # Keep feature contract explicit
    assert set(clinical) == set(CLINICAL_FEATURE_NAMES)

    analyze = st.button("Analyze", type="primary", disabled=ct_file is None)

    if ct_file is not None:
        st.image(ct_file, caption="CT preview", use_container_width=True)
    if xray_file is not None:
        st.image(xray_file, caption="X-ray preview", use_container_width=True)

    if analyze and ct_file is not None:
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
            st.session_state["last_xray_bytes"] = xray_file.getvalue() if xray_file else None
            st.session_state["last_clinical"] = clinical
            st.success("Analysis complete — open **Patient Report** in the sidebar.")
            render_result_banner(result)
        except FileNotFoundError as exc:
            st.error(str(exc))
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 — show friendly UI error
            st.error(f"Unexpected error during analysis: {exc}")
