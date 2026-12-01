"""Train / build normal reference memory bank page."""

import pandas as pd
import streamlit as st

from app.ui_helpers import (
    discover_categories_cached,
    list_saved_models_cached,
    render_page_banner,
)
from src.anomaly_detector import get_model_path, load_detector_for_category
from src.config import DATASET_ROOT, MODELS_DIR, PatchCoreConfig
from src.dataset import MVTecDataset
from src.patchcore import PatchCoreDetector

render_page_banner(
    eyebrow="MEMORY BANK STUDIO",
    title="Train Normal Reference Model",
    subtitle="Build a compact coreset memory bank from defect-free train/good images while keeping ResNet18 frozen.",
)

available_categories = discover_categories_cached()
if not available_categories:
    st.error(
        f"No MVTec AD categories found in `{DATASET_ROOT}`.",
        icon=":material/error:",
    )
    st.stop()

with st.container(border=True):
    st.subheader(":material/tune: Memory Bank Configuration")
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        category = st.selectbox(
            "Dataset category",
            options=available_categories,
            index=available_categories.index(st.session_state["selected_category"])
            if st.session_state["selected_category"] in available_categories
            else 0,
            key="train_category_select",
        )
        st.session_state["selected_category"] = category

        coreset_pct = st.slider(
            "Coreset sampling percentage (%)",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            key="train_coreset_slider",
        )
        image_size = st.segmented_control(
            "Input resolution",
            options=[224, 256],
            default=224,
            key="train_res_control",
        )

    with col2:
        batch_size = st.segmented_control(
            "Batch size (8GB VRAM safe)",
            options=[8, 16, 32],
            default=16,
            key="train_batch_control",
        )
        threshold_pct = st.slider(
            "Normal validation threshold percentile",
            min_value=90.0,
            max_value=99.9,
            value=99.0,
            step=0.5,
            key="train_thresh_slider",
        )
        n_neighbors = st.segmented_control(
            "Nearest neighbors (k)",
            options=[1, 3, 5],
            default=1,
            key="train_knn_control",
        )

    b1, b2 = st.columns(2, gap="small")
    with b1:
        start_train = st.button(
            "Build & Save Memory Bank",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )
    with b2:
        load_saved = st.button(
            "Load Saved Checkpoint",
            icon=":material/folder_open:",
            width="stretch",
        )

if load_saved:
    model_path = get_model_path(category, MODELS_DIR)
    if not model_path.exists():
        st.warning(
            f"No saved checkpoint found at `{model_path}`.",
            icon=":material/warning:",
        )
    else:
        det = load_detector_for_category(category, MODELS_DIR)
        st.session_state["detectors"][category] = det
        st.success(
            f"Loaded `{category}` memory bank ({len(det.memory_bank):,} patches, "
            f"threshold={det.threshold:.4f}).",
            icon=":material/check_circle:",
        )

if start_train:
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def on_progress(frac: float, msg: str) -> None:
        progress_bar.progress(min(max(float(frac), 0.0), 1.0))
        status_text.text(msg)

    try:
        train_ds = MVTecDataset(
            category,
            split="train",
            image_size=image_size or 224,
            dataset_root=DATASET_ROOT,
        )
        cfg = PatchCoreConfig(
            image_size=image_size or 224,
            batch_size=batch_size or 16,
            coreset_ratio=coreset_pct / 100.0,
            threshold_percentile=threshold_pct,
            n_neighbors=n_neighbors or 1,
        )
        detector = PatchCoreDetector(config=cfg)
        summary = detector.fit(train_ds, progress_callback=on_progress)
        saved_path = detector.save(get_model_path(category, MODELS_DIR))
        st.session_state["detectors"][category] = detector
        list_saved_models_cached.clear()

        st.success(
            f"Memory bank built and saved to `{saved_path}`.",
            icon=":material/check_circle:",
        )
        with st.expander("Training Summary", expanded=True):
            st.json(summary)
    except Exception as exc:
        st.error(f"Training failed: {exc}", icon=":material/error:")

saved_models = list_saved_models_cached()
with st.container(border=True):
    st.subheader(":material/save: Saved Model Registry")
    if not saved_models:
        st.info("No saved memory banks yet.", icon=":material/info:")
    else:
        rows = []
        for cat in saved_models:
            p = get_model_path(cat, MODELS_DIR)
            size_mb = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0
            rows.append(
                {
                    "Category": cat,
                    "Checkpoint": p.name,
                    "Size (MB)": size_mb,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
