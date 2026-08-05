"""Login / Sign up for doctors."""

from __future__ import annotations

import streamlit as st

from src.ui.components import clear_clinic_session, get_auth_repo
from src.ui.theme import COL_AUTH, FONT_BRAND_PX, FONT_BRAND_SUB_PX, FONT_SECTION_PX


def render() -> None:
    st.markdown(
        f"<div style='line-height:1.2;margin-bottom:0.5rem;'>"
        f"<div style='font-size:{FONT_BRAND_PX};font-weight:700;letter-spacing:-0.02em;'>"
        f"LungMM-Detect</div>"
        f"<div style='font-size:{FONT_BRAND_SUB_PX};opacity:0.72;margin-top:0.2rem;'>"
        f"Lung Cancer Detection Using Multimodalities</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='font-size:{FONT_SECTION_PX};font-weight:600;margin:0.75rem 0 0.35rem 0;'>"
        f"Doctor access</p>",
        unsafe_allow_html=True,
    )
    st.caption("Academic demo accounts — not hospital SSO. Passwords are stored hashed locally.")

    auth = get_auth_repo()
    form_col, _ = st.columns(COL_AUTH)
    with form_col:
        tab_login, tab_signup = st.tabs(["Login", "Sign up"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input(
                    "Email", key="login_email", autocomplete="username"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    key="login_password",
                    autocomplete="current-password",
                )
                submitted = st.form_submit_button("Login", type="primary")
                if submitted:
                    try:
                        doctor = auth.login(email=email, password=password)
                        clear_clinic_session()
                        st.session_state["doctor"] = doctor
                        st.session_state["nav_page"] = "Dashboard"
                        st.success(f"Welcome back, {doctor['full_name']}")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with tab_signup:
            with st.form("signup_form"):
                full_name = st.text_input("Full name", placeholder="Dr. Ada Lovelace")
                email = st.text_input(
                    "Email", key="signup_email", autocomplete="username"
                )
                password = st.text_input(
                    "Password (min 6 chars)",
                    type="password",
                    key="signup_password",
                    autocomplete="new-password",
                )
                password2 = st.text_input(
                    "Confirm password",
                    type="password",
                    key="signup_password2",
                    autocomplete="new-password",
                )
                submitted = st.form_submit_button("Create account", type="primary")
                if submitted:
                    if password != password2:
                        st.error("Passwords do not match")
                    else:
                        try:
                            doctor = auth.signup(
                                full_name=full_name, email=email, password=password
                            )
                            public = {k: v for k, v in doctor.items() if k != "_password_hash"}
                            clear_clinic_session()
                            st.session_state["doctor"] = public
                            st.session_state["nav_page"] = "Dashboard"
                            st.success(f"Account created. Welcome, {public['full_name']}")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
