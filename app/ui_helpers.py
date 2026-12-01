"""Shared state, caching, branding, and model-loading helpers for the Streamlit UI."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detector import get_model_path, list_saved_models, load_detector_for_category
from src.config import DATASET_ROOT, DEFAULT_CATEGORY, MODELS_DIR, RESULTS_DIR
from src.dataset import discover_categories, get_category_stats
from src.patchcore import PatchCoreDetector
from src.utils import get_device_info


def init_app_state() -> None:
    """Initialize shared session state keys once."""
    if "detectors" not in st.session_state:
        st.session_state["detectors"] = {}
    if "selected_category" not in st.session_state:
        available = discover_categories_cached()
        st.session_state["selected_category"] = (
            DEFAULT_CATEGORY
            if DEFAULT_CATEGORY in available
            else (available[0] if available else DEFAULT_CATEGORY)
        )
    if "eval_results" not in st.session_state:
        st.session_state["eval_results"] = {}


@st.cache_data(ttl=30)
def discover_categories_cached() -> List[str]:
    """Discover available MVTec AD categories on disk."""
    return discover_categories(DATASET_ROOT)


@st.cache_data(ttl=60)
def get_category_stats_cached(category: str) -> Dict[str, object]:
    """Return cached dataset statistics for a category."""
    return get_category_stats(category, DATASET_ROOT)


@st.cache_data(ttl=15)
def list_saved_models_cached() -> List[str]:
    """List categories with saved memory bank checkpoints."""
    return list_saved_models(MODELS_DIR)


@st.cache_data(ttl=300)
def get_device_info_cached() -> Dict[str, object]:
    """Return hardware and PyTorch environment details."""
    return get_device_info()


def get_cached_eval_metrics(category: str) -> Optional[Dict[str, Any]]:
    """Return cached evaluation metrics from session or disk if available."""
    if category in st.session_state.get("eval_results", {}):
        return st.session_state["eval_results"][category]
    metrics_path = RESULTS_DIR / category / "evaluation_metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def get_detector(category: str) -> Optional[PatchCoreDetector]:
    """Get a fitted detector from session state or load its saved checkpoint."""
    detectors = st.session_state["detectors"]
    if category in detectors:
        return detectors[category]
    model_path = get_model_path(category, MODELS_DIR)
    if model_path.exists():
        try:
            det = load_detector_for_category(category, MODELS_DIR)
            detectors[category] = det
            return det
        except Exception:
            return None
    return None


def render_page_banner(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a sleek enterprise page header strip."""
    st.html(
        f"""
        <div style="
            background: linear-gradient(135deg, rgba(20, 26, 36, 0.95) 0%, rgba(15, 23, 42, 0.85) 100%);
            border: 1px solid #242E42;
            border-left: 3px solid #3B82F6;
            border-radius: 10px;
            padding: 18px 24px;
            margin-bottom: 18px;
        ">
            <div style="
                font-family: 'JetBrains Mono', monospace;
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.12em;
                color: #60A5FA;
                text-transform: uppercase;
                margin-bottom: 6px;
            ">{eyebrow}</div>
            <div style="
                font-size: 24px;
                font-weight: 700;
                color: #F8FAFC;
                letter-spacing: -0.02em;
                margin-bottom: 4px;
            ">{title}</div>
            <div style="
                font-size: 14px;
                color: #94A3B8;
                line-height: 1.45;
            ">{subtitle}</div>
        </div>
        """
    )
