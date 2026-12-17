"""REGIME AI Streamlit entry point."""
import streamlit as st

from dashboard.components import show_error
from dashboard.data_loader import DataError
from dashboard.navigation import render
from dashboard.settings import SERVICE_NAME
from dashboard.theme import apply_theme

st.set_page_config(page_title=SERVICE_NAME, page_icon="📊", layout="wide")
apply_theme()
try:
    render()
except DataError as error:
    show_error(error)
