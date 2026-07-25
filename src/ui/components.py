"""Shared Streamlit UI building blocks."""

from __future__ import annotations

import streamlit as st

from src.utils.constants import DISCLAIMER


def show_disclaimer() -> None:
    st.caption(f"**Disclaimer:** {DISCLAIMER}")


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
