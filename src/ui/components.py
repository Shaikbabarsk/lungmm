"""Shared Streamlit UI building blocks."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.utils.constants import DISCLAIMER


def show_disclaimer() -> None:
    st.caption(f"**Disclaimer:** {DISCLAIMER}")


def inject_app_css() -> None:
    """Stable layout: capped content width, left-aligned, sidebar footer at bottom."""
    from src.ui.theme import (
        CONTENT_MAX_WIDTH,
        FONT_BUTTON_PX,
        FONT_NAV_ITEM_PX,
        FONT_NAV_LABEL_PX,
    )

    st.markdown(
        f"""
<style>
  /* Prevent sparse full-bleed stretching that feels like zoom/scale issues */
  html, body, [data-testid="stAppViewContainer"] {{
    font-size: 16px;
  }}
  section.main > div.block-container {{
    max-width: {CONTENT_MAX_WIDTH};
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    padding-left: 1.75rem;
    padding-right: 1.75rem;
    margin-left: 0;
    margin-right: auto;
  }}
  /* Sidebar: stack content and pin doctor/logout to bottom-left */
  section[data-testid="stSidebar"] > div {{
    height: 100%;
  }}
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    display: flex !important;
    flex-direction: column !important;
    min-height: calc(100vh - 1.5rem);
  }}
  .lungmm-sidebar-push {{
    flex: 1 1 auto;
    min-height: 1.5rem;
  }}
  .lungmm-sidebar-footer {{
    margin-top: auto;
    padding-top: 0.75rem;
    padding-bottom: 0.35rem;
  }}
  /* Navigation label + 4 submenu items — slightly larger */
  section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
  section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p {{
    font-size: {FONT_NAV_LABEL_PX} !important;
    font-weight: 600 !important;
  }}
  section[data-testid="stSidebar"] [role="radiogroup"] label p,
  section[data-testid="stSidebar"] [data-baseweb="radio"] div {{
    font-size: {FONT_NAV_ITEM_PX} !important;
  }}
  section[data-testid="stSidebar"] [role="radiogroup"] label {{
    font-size: {FONT_NAV_ITEM_PX} !important;
  }}
  div[data-testid="stDataFrame"] {{
    max-width: 100%;
  }}
  /* Standard button text — Dashboard New Case / Open History reference */
  button[kind="primary"],
  button[kind="secondary"],
  button[kind="primaryFormSubmit"],
  button[kind="secondaryFormSubmit"],
  [data-testid="stBaseButton-primary"],
  [data-testid="stBaseButton-secondary"],
  [data-testid="stDownloadButton"] button,
  div[data-testid="stFormSubmitButton"] button {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
  }}
  button[kind="primary"] p,
  button[kind="secondary"] p,
  button[kind="primaryFormSubmit"] p,
  button[kind="secondaryFormSubmit"] p,
  [data-testid="stBaseButton-primary"] p,
  [data-testid="stBaseButton-secondary"] p,
  [data-testid="stDownloadButton"] button p,
  div[data-testid="stFormSubmitButton"] button p {{
    font-size: {FONT_BUTTON_PX} !important;
    line-height: 1.25 !important;
    margin: 0 !important;
    padding: 0 !important;
    text-align: center !important;
  }}
  /* History tertiary action buttons — compact icon-only, no box */
  div[data-testid="stTooltipHoverTarget"] button[kind="tertiary"],
  button[kind="tertiary"] {{
    min-height: 1.5rem !important;
    height: 1.5rem !important;
    padding: 0.1rem 0.25rem !important;
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
  }}
  /* History search: real icon button overlaid on the right of the field */
  [data-testid="stVerticalBlock"]:has(.lungmm-search-anchor)
    [data-testid="stTextInput"] input {{
    padding-right: 2.4rem !important;
  }}
  [data-testid="stVerticalBlock"]:has(.lungmm-search-anchor)
    form [data-testid="stHorizontalBlock"] {{
    gap: 0 !important;
  }}
  [data-testid="stVerticalBlock"]:has(.lungmm-search-anchor)
    form [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {{
    margin-left: -2.5rem !important;
    z-index: 5;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
  }}
  [data-testid="stVerticalBlock"]:has(.lungmm-search-anchor) form {{
    border: none !important;
    padding: 0 !important;
  }}
  /* Anchor must stay in DOM for :has() CSS, but its Streamlit wrapper
     must not take height — otherwise Register sits higher than Search. */
  .lungmm-search-anchor {{
    display: none;
  }}
  [data-testid="stMarkdownContainer"]:has(.lungmm-search-anchor),
  div:has(> .lungmm-search-anchor) {{
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
  }}
  /* Keep History search + Register on one baseline */
  [data-testid="stHorizontalBlock"]:has(.lungmm-search-anchor) {{
    align-items: flex-end !important;
  }}
  /* Hide form/input hints that collide with password eye + browser autofill icons */
  [data-testid="InputInstructions"] {{
    display: none !important;
  }}
  /* Keep only Streamlit's eye — hide browser password-manager icons that overlap it */
  [data-testid="stTextInput"] input[type="password"]::-webkit-credentials-auto-fill-button,
  [data-testid="stTextInput"] input[type="password"]::-webkit-strong-password-auto-fill-button,
  [data-testid="stTextInput"] input[type="password"]::-webkit-contacts-auto-fill-button,
  [data-testid="stTextInput"] input::-webkit-credentials-auto-fill-button,
  [data-testid="stTextInput"] input::-webkit-strong-password-auto-fill-button,
  [data-testid="stTextInput"] input::-webkit-contacts-auto-fill-button {{
    visibility: hidden !important;
    display: none !important;
    pointer-events: none !important;
    opacity: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    position: absolute !important;
    right: 0 !important;
  }}
  [data-testid="stTextInput"] input[type="password"]::-ms-reveal,
  [data-testid="stTextInput"] input[type="password"]::-ms-clear {{
    display: none !important;
  }}
  /* Room for Streamlit show/hide password control on the right */
  [data-testid="stTextInput"] input[type="password"],
  [data-testid="stTextInput"] input[autocomplete="current-password"],
  [data-testid="stTextInput"] input[autocomplete="new-password"] {{
    padding-right: 2.75rem !important;
  }}
  /* Patient Details: click image to open preview — scoped to the scan column only
     (do not use stVerticalBlock:has — that also matches ancestors and hides View buttons) */
  .lungmm-scan-tile {{
    display: none;
  }}
  [data-testid="stMarkdownContainer"]:has(.lungmm-scan-tile),
  div:has(> .lungmm-scan-tile) {{
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
  }}
  [data-testid="stColumn"]:has(.lungmm-scan-tile) {{
    position: relative !important;
  }}
  /* Same frame size so CT / X-ray tops, bottoms, and captions line up */
  [data-testid="stColumn"]:has(.lungmm-scan-tile) [data-testid="stImage"] {{
    width: 100% !important;
    min-height: 240px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
  }}
  [data-testid="stColumn"]:has(.lungmm-scan-tile) [data-testid="stImage"] img {{
    width: 100% !important;
    height: 240px !important;
    max-height: 240px !important;
    object-fit: contain !important;
    object-position: center center !important;
    background: rgba(0, 0, 0, 0.35) !important;
  }}
  [data-testid="stColumn"]:has(.lungmm-scan-tile) div[data-testid="stButton"] {{
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    height: 240px !important;
    bottom: auto !important;
    z-index: 6 !important;
    margin: 0 !important;
    width: 100% !important;
  }}
  [data-testid="stColumn"]:has(.lungmm-scan-tile) div[data-testid="stButton"] > button,
  [data-testid="stColumn"]:has(.lungmm-scan-tile) button[kind="tertiary"] {{
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    opacity: 0 !important;
    cursor: pointer !important;
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    padding: 0 !important;
  }}
</style>
""",
        unsafe_allow_html=True,
    )


def render_sidebar_doctor(doctor: dict[str, Any]) -> None:
    """Signed-in block + Logout, intended to sit at the bottom of the sidebar."""
    st.sidebar.markdown('<div class="lungmm-sidebar-push"></div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="lungmm-sidebar-footer">', unsafe_allow_html=True)
    st.sidebar.markdown("---")
    name = doctor.get("full_name") or "Doctor"
    email = doctor.get("email") or ""
    doctor_id = doctor.get("doctor_id") or ""
    lines = [f"**Signed in**  \n{name}"]
    if doctor_id:
        lines.append(f"`{doctor_id}`")
    if email:
        lines.append(f"`{email}`")
    st.sidebar.markdown("  \n".join(lines))
    if st.sidebar.button("Logout", use_container_width=True):
        logout_doctor()
        st.rerun()
    st.sidebar.markdown("</div>", unsafe_allow_html=True)


def get_logged_in_doctor() -> dict[str, Any] | None:
    return st.session_state.get("doctor")


def require_doctor() -> dict[str, Any] | None:
    """Return doctor dict if logged in; otherwise None."""
    return get_logged_in_doctor()


def logout_doctor() -> None:
    st.session_state.pop("doctor", None)
    clear_clinic_session()
    st.session_state["nav_page"] = "Dashboard"


def clear_clinic_session() -> None:
    """Drop patient/visit UI state so another doctor cannot see prior session data."""
    for key in (
        "active_patient",
        "detail_patient_id",
        "edit_patient_id",
        "last_result",
        "last_visit_id",
        "last_saved_patient_id",
        "last_ct_bytes",
        "last_xray_bytes",
        "last_clinical",
        "register_mode",
    ):
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if str(key).startswith("detail_visit_"):
            st.session_state.pop(key, None)


def require_doctor_id() -> str | None:
    """Return logged-in doctor_id, or None if missing."""
    doctor = get_logged_in_doctor()
    if not doctor:
        return None
    doc_id = (doctor.get("doctor_id") or "").strip()
    return doc_id or None


def get_doctor_profile() -> dict[str, str]:
    doctor = get_logged_in_doctor()
    if doctor:
        return {
            "name": doctor.get("full_name") or "Doctor",
            "email": doctor.get("email") or "",
            "doctor_id": doctor.get("doctor_id") or "",
            "avatar": "",
        }
    return {"name": "Doctor", "email": "", "doctor_id": "", "avatar": ""}


def render_top_bar(*, show_doctor: bool = False) -> None:
    """Brand header. Doctor profile is sidebar-only unless ``show_doctor`` (Dashboard)."""
    from src.ui.theme import (
        FONT_BRAND_PX,
        FONT_BRAND_SUB_PX,
        FONT_PROFILE_EMAIL_PX,
        FONT_PROFILE_ID_PX,
        FONT_PROFILE_NAME_PX,
    )

    brand_html = (
        "<div style='line-height:1.2;'>"
        f"<div style='font-size:{FONT_BRAND_PX};font-weight:700;letter-spacing:-0.02em;'>"
        "LungMM-Detect</div>"
        f"<div style='font-size:{FONT_BRAND_SUB_PX};opacity:0.72;margin-top:0.2rem;'>"
        "Lung Cancer Detection Using Multimodalities</div>"
        "</div>"
    )

    if not show_doctor:
        st.markdown(brand_html, unsafe_allow_html=True)
        return

    profile = get_doctor_profile()
    left, right = st.columns([3, 2])
    with left:
        st.markdown(brand_html, unsafe_allow_html=True)
    with right:
        email_line = profile["email"] or "Signed in"
        doc_id = profile.get("doctor_id") or ""
        id_line = (
            f"<div style='font-size:{FONT_PROFILE_ID_PX};opacity:0.65;margin-top:0.15rem;'>"
            f"<code>{doc_id}</code></div>"
            if doc_id
            else ""
        )
        st.markdown(
            "<div style='text-align:right;padding-top:0.15rem;line-height:1.35;'>"
            f"<div style='font-size:{FONT_PROFILE_NAME_PX};font-weight:700;'>{profile['name']}</div>"
            f"<div style='font-size:{FONT_PROFILE_EMAIL_PX};opacity:0.8;'>{email_line}</div>"
            f"{id_line}"
            "</div>",
            unsafe_allow_html=True,
        )


def render_result_banner(result: dict) -> None:
    """Diagram outcomes + disease summary + class probabilities (shared clinic UI)."""
    # Ensure outcomes exist when rebuilding from older visit rows
    if "detection" not in result or "staging" not in result or "risk_pct" not in result:
        from src.inference.postprocess import derive_diagram_outcomes

        label_key = str(result.get("label_key") or result.get("label") or "").lower()
        probs = result.get("probs") or {}
        result = {**result, **derive_diagram_outcomes(label_key=label_key, probs=probs)}

    detection = result.get("detection") or "—"
    staging = result.get("staging") or "—"
    risk_pct = result.get("risk_pct")
    if risk_pct is None:
        risk_pct = result.get("risk_score", "—")
    risk_txt = f"{risk_pct}" if isinstance(risk_pct, str) else f"{float(risk_pct):.1f}"

    o1, o2, o3 = st.columns(3)
    o1.write(f"**Cancer Detection**  \n{detection}")
    o2.write(f"**Cancer Staging**  \n{staging}")
    o3.write(f"**Risk Prediction**  \n{risk_txt}")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    tone = result.get("tone", "success")
    conf = result.get("confidence_pct", 0.0)
    banner = result.get("banner", "Result")
    label = result_badge(result.get("label_key") or result.get("label"))

    # Soft clinical accents (dark UI) — not stacked Streamlit alert boxes
    palette = {
        "danger": ("#e07070", "rgba(224, 112, 112, 0.10)"),
        "warning": ("#c9a227", "rgba(201, 162, 39, 0.10)"),
        "success": ("#5aaf7e", "rgba(90, 175, 126, 0.10)"),
    }
    accent, bg = palette.get(tone, palette["success"])

    st.markdown(
        f"""
<div style="
  border-left:3px solid {accent};
  background:{bg};
  padding:0.9rem 1.1rem;
  border-radius:0.4rem;
  margin:0.15rem 0 0.85rem 0;
">
  <div style="font-size:1.05rem;font-weight:600;letter-spacing:-0.01em;">{banner}</div>
  <div style="margin-top:0.4rem;font-size:0.95rem;line-height:1.45;opacity:0.92;">
    <span style="font-weight:600;">{label}</span>
    <span style="opacity:0.65;"> · </span>
    <span style="opacity:0.85;">Confidence {conf}%</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if result.get("uncertain"):
        threshold_pct = round(float(result.get("confidence_threshold", 0.5)) * 100.0, 0)
        st.caption(
            f"Low confidence (< {threshold_pct:.0f}%). Academic demo suggestion only — "
            "not a clinical diagnosis."
        )

    probs = result.get("probs") or {}
    if not probs:
        return

    st.markdown(
        "<p style='font-size:0.95rem;font-weight:600;margin:0.35rem 0 0.55rem 0;"
        "opacity:0.9;'>Class probabilities</p>",
        unsafe_allow_html=True,
    )
    # Stable display order
    order = ("normal", "benign", "malignant")
    items = [(k, probs[k]) for k in order if k in probs]
    items.extend((k, v) for k, v in probs.items() if k not in dict(items))

    for name, value in items:
        pct = float(value) * 100.0
        c1, c2, c3 = st.columns([1.1, 3.2, 0.7])
        c1.write(result_badge(name))
        c2.progress(min(max(float(value), 0.0), 1.0))
        c3.caption(f"{pct:.1f}%")


def result_badge(label: str | None) -> str:
    """Display form for class labels (DB/model store lowercase keys)."""
    if not label:
        return "—"
    key = str(label).lower().strip()
    pretty = {"malignant": "Malignant", "benign": "Benign", "normal": "Normal"}
    return pretty.get(key, str(label).capitalize())


def get_repo():
    if "records_repo" not in st.session_state:
        from src.records import RecordsRepository

        st.session_state["records_repo"] = RecordsRepository()
    return st.session_state["records_repo"]


def get_auth_repo():
    if "auth_repo" not in st.session_state:
        from src.records import AuthRepository

        st.session_state["auth_repo"] = AuthRepository()
    return st.session_state["auth_repo"]


def set_active_patient(patient: dict[str, Any] | None) -> None:
    st.session_state["active_patient"] = patient


def get_active_patient() -> dict[str, Any] | None:
    return st.session_state.get("active_patient")


def start_fresh_new_case() -> None:
    """Clear active patient / prior save UI and open New Case on the register form."""
    set_active_patient(None)
    st.session_state["register_mode"] = False
    for key in (
        "nc_ct",
        "nc_xray",
        "last_result",
        "last_visit_id",
        "last_saved_patient_id",
    ):
        st.session_state.pop(key, None)
    navigate_to("New Case")


def navigate_to(page: str) -> None:
    """Switch main view. Radio sync happens at the start of the next run (before the widget)."""
    st.session_state["nav_page"] = page
    st.session_state["_nav_pending"] = page
