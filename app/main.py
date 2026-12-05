"""
Human Movement Analysis — Interactive Research and Movement Simulation Platform.

Run from the project root:

    streamlit run app/main.py
"""

import sys
from pathlib import Path

import streamlit as st

# Make `utils` and `components` importable from the page scripts no matter
# how the app is launched.
APP_DIRECTORY = str(Path(__file__).resolve().parent)
if APP_DIRECTORY not in sys.path:
    sys.path.insert(0, APP_DIRECTORY)

from utils import style  # noqa: E402

FAVICON = Path(__file__).resolve().parent / "assets" / "logo" / "favicon-48.png"

st.set_page_config(
    page_title="Human Movement Analysis",
    page_icon=str(FAVICON) if FAVICON.exists() else "◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(path, title=title, icon=icon, default=(index == 0))
    for index, (path, title, icon) in enumerate(style.NAVIGATION)
]

# The default navigation menu is hidden; style.sidebar() draws our own.
navigation = st.navigation(pages, position="hidden")
style.sidebar()
navigation.run()
