"""Shared Streamlit UI building blocks."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.utils.constants import DISCLAIMER
from src.utils.config import load_config


def show_disclaimer() -> None:
    st.caption(f"**Disclaimer:** {DISCLAIMER}")


def get_doctor_profile() -> dict[str, str]:
    cfg = load_config()
    ui = cfg.ui if hasattr(cfg, "ui") else {}
    name = ui.get("doctor_name", "Dr. Aditya Joshi") if isinstance(ui, dict) else getattr(ui, "doctor_name", "Dr. Aditya Joshi")
    avatar = ui.get("doctor_avatar", "") if isinstance(ui, dict) else getattr(ui, "doctor_avatar", "")
    return {"name": name or "Doctor", "avatar": avatar or ""}


def render_top_bar() -> None:
    """Brand left, doctor profile right (dashboard-style header)."""
    profile = get_doctor_profile()
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### LungMM-Detect")
        show_disclaimer()
    with right:
        st.markdown(
            f"<div style='text-align:right; padding-top:0.4rem;'>"
            f"<strong>{profile['name']}</strong><br/>"
            f"<span style='opacity:0.7;font-size:0.85rem;'>Clinician profile (demo)</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_result_banner(result: dict) -> None:
    tone = result.get("tone", "success")
    conf = result.get("confidence_pct", 0.0)
    banner = result.get("banner", "Result")
    label = result.get("label", "")

    if tone == "danger":
        st.error(f"**{banner}** — Confidence: {conf}%  \nPredicted class: **{label}**")
    elif tone == "warning":
        st.warning(f"**{banner}** — Confidence: {conf}%  \nPredicted class: **{label}**")
    else:
        st.success(f"**{banner}** — Confidence: {conf}%  \nPredicted class: **{label}**")

    if result.get("uncertain"):
        threshold_pct = round(float(result.get("confidence_threshold", 0.5)) * 100.0, 0)
        st.info(
            f"Low confidence (< {threshold_pct:.0f}%). Treat this as an uncertain model "
            "suggestion only — suitable for academic demo discussion, not clinical use."
        )

    with st.expander("Class probabilities", expanded=True):
        probs = result.get("probs", {})
        for name, value in probs.items():
            st.write(f"- **{name.capitalize()}**: {value * 100:.1f}%")
            st.progress(min(max(float(value), 0.0), 1.0))


def result_badge(label: str | None) -> str:
    if not label:
        return "—"
    key = str(label).lower()
    if key == "malignant":
        return "Malignant"
    if key == "benign":
        return "Benign"
    if key == "normal":
        return "Normal"
    return str(label)


def get_repo():
    if "records_repo" not in st.session_state:
        from src.records import RecordsRepository

        st.session_state["records_repo"] = RecordsRepository()
    return st.session_state["records_repo"]


def set_active_patient(patient: dict[str, Any] | None) -> None:
    st.session_state["active_patient"] = patient


def get_active_patient() -> dict[str, Any] | None:
    return st.session_state.get("active_patient")


def navigate_to(page: str) -> None:
    st.session_state["nav_page"] = page
