"""Clinic UI type scale (Dashboard is the reference). Streamlit app sans / Source Sans."""

from __future__ import annotations

# Brand (top bar / auth hero)
FONT_BRAND_PX = "2.15rem"
FONT_BRAND_SUB_PX = "0.95rem"

# Page title / Welcome line (below brand, above section titles)
FONT_PAGE_TITLE_PX = "1.65rem"
FONT_WELCOME_PX = FONT_PAGE_TITLE_PX  # alias used on Dashboard

# Section titles e.g. Recent patients, Patient, Visits
FONT_SECTION_PX = "1.2rem"

# Nested subsection under a section (e.g. Clinical / Scans / Prediction under Visit details)
FONT_SUBSECTION_PX = "1rem"

# Doctor profile (top bar right)
FONT_PROFILE_NAME_PX = "1.35rem"
FONT_PROFILE_EMAIL_PX = "1.05rem"
FONT_PROFILE_ID_PX = "0.9rem"

SECTION_GAP_HTML = "<div style='height:1.75rem;'></div>"

# Column ratios for compact controls (content + spacer) — left-aligned, not full-bleed
COL_FIELD = [1.35, 2.65]
COL_SEARCH = [1.45, 2.55]
COL_PHONE_GENDER = [1.15, 1.05, 1.8]  # Phone + Gender on register / edit
COL_DATE_TIME = [0.95, 0.95, 2.1]
COL_BTN = [0.95, 3.05]
COL_BTN_PAIR = [0.95, 0.95, 2.1]
COL_AUTH = [1.75, 1.25]  # Login / Sign up fields a bit wider
COL_QUICK = [1.0, 1.0, 3.0]  # Dashboard New Case + History, left-aligned

# Sidebar navigation type
FONT_NAV_LABEL_PX = "1.05rem"
FONT_NAV_ITEM_PX = "1.05rem"

# Standard button label size (Dashboard New Case / Open History reference)
FONT_BUTTON_PX = "0.9rem"

# Stable main content width (avoids stretched “zoomed” wide layouts)
CONTENT_MAX_WIDTH = "1080px"


def page_title(text: str) -> str:
    return (
        f"<p style='font-size:{FONT_PAGE_TITLE_PX};font-weight:600;"
        f"margin:1.1rem 0 0.25rem 0;'>{text}</p>"
    )


def section_heading(text: str) -> str:
    return (
        f"<p style='font-size:{FONT_SECTION_PX};font-weight:600;"
        f"margin:0 0 0.5rem 0;'>{text}</p>"
    )


def subsection_heading(text: str) -> str:
    """Same size for every nested heading under a section (e.g. Visit details)."""
    return (
        f"<p style='font-size:{FONT_SUBSECTION_PX};font-weight:600;"
        f"margin:0 0 0.4rem 0;opacity:0.92;'>{text}</p>"
    )
