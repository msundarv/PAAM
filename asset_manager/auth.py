import streamlit as st
from hmac import compare_digest


def require_sign_in() -> None:
    try:
        credentials = st.secrets["paam"]
        username = credentials["username"]
        password = credentials["password"]
    except (FileNotFoundError, KeyError, TypeError):
        username = password = None

    if (
        not isinstance(username, str)
        or not username.strip()
        or not isinstance(password, str)
        or not password.strip()
    ):
        st.error(
            "Sign-in is unavailable. Set the PAAM username and password in Streamlit secrets."
        )
        st.stop()

    if st.session_state.get("paam_signed_in") is True:
        st.sidebar.button("Sign out", on_click=st.session_state.clear)
        return

    with st.form("paam_sign_in", clear_on_submit=True):
        entered_username = st.text_input("Username")
        entered_password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")

    if submitted:
        password_matches = compare_digest(
            entered_password.encode("utf-8"), password.encode("utf-8")
        )
        if password_matches and entered_username == username:
            st.session_state["paam_signed_in"] = True
            st.rerun()
        st.error("Incorrect username or password.")
    st.stop()
