"""Shared UI helpers for the Streamlit multi-page app."""

from pathlib import Path
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ITC_LOGO = ASSETS_DIR / "itc_logo.jpg"
DEPI_LOGO = ASSETS_DIR / "depi_logo.jpg"


def render_corner_logos():
    """Display the ITC and DEPI logos in the top-right corner of the page."""
    _, col1, col2 = st.columns([8, 1, 1])
    with col1:
        if ITC_LOGO.exists():
            st.image(str(ITC_LOGO), width=75)
    with col2:
        if DEPI_LOGO.exists():
            st.image(str(DEPI_LOGO), width=75)
