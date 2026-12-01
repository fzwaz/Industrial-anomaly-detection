"""AegisVision AI — Industrial Defect Detection & Anomaly Localization Dashboard."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import init_app_state

st.set_page_config(
    page_title="AegisVision AI · Industrial Defect Detection",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

init_app_state()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/dashboard:",
        help="Executive summary, live model telemetry, and system architecture.",
        default=True,
    ),
    st.Page(
        "app_pages/inspect.py",
        title="Inspect",
        icon=":material/search_check:",
        help="Run real-time anomaly detection and defect localization on product images.",
    ),
    st.Page(
        "app_pages/evaluation.py",
        title="Evaluation",
        icon=":material/analytics:",
        help="Image-level and pixel-level test metrics, confusion matrix, and ROC curves.",
    ),
    st.Page(
        "app_pages/train.py",
        title="Train",
        icon=":material/model_training:",
        help="Build and save a PatchCore-inspired normal memory bank.",
    ),
    st.Page(
        "app_pages/dataset.py",
        title="Dataset",
        icon=":material/photo_library:",
        help="Explore normal images, defective samples, and ground-truth masks.",
    ),
    st.Page(
        "app_pages/about.py",
        title="Architecture",
        icon=":material/hub:",
        help="How ResNet18 feature extraction and PatchCore localization work.",
    ),
]

current_page = st.navigation(pages, position="top")
current_page.run()
