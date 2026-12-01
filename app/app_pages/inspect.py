"""Interactive image inspection workbench."""

import io
from typing import Optional

import streamlit as st
from PIL import Image

from app.ui_helpers import (
    discover_categories_cached,
    get_detector,
    list_saved_models_cached,
    render_page_banner,
)
from src.config import DATASET_ROOT
from src.dataset import MVTecDataset
from src.visualization import create_binary_mask, create_heatmap, create_overlay

render_page_banner(
    eyebrow="REAL-TIME INSPECTION WORKBENCH",
    title="Visual Defect Detection & Localization",
    subtitle="Upload a product image or select a held-out test sample to compute anomaly scores, heatmaps, overlays, and binary defect masks.",
)

available_categories = discover_categories_cached()
saved_models = list_saved_models_cached()
selectable = sorted(set(available_categories) | set(saved_models))

if not selectable:
    st.warning("No categories or saved models found.", icon=":material/warning:")
    st.stop()

ctrl_col, view_col = st.columns([1.0, 2.3], gap="medium")

with ctrl_col:
    with st.container(border=True):
        st.subheader(":material/tune: Inspection Controls")
        category = st.selectbox(
            "Model category",
            options=selectable,
            index=selectable.index(st.session_state["selected_category"])
            if st.session_state["selected_category"] in selectable
            else 0,
            key="inspect_category_select",
        )
        st.session_state["selected_category"] = category

        detector = get_detector(category)
        if detector is None or not detector.is_fitted:
            st.warning(
                f"No trained memory bank found for `{category}`. "
                "Open the **Train** page to build one.",
                icon=":material/warning:",
            )
            st.stop()

        threshold = st.slider(
            "Anomaly threshold",
            min_value=float(max(0.1, detector.threshold * 0.25)),
            max_value=float(detector.threshold * 2.5),
            value=float(detector.threshold),
            step=0.05,
            key="inspect_threshold_slider",
        )
        overlay_alpha = st.slider(
            "Heatmap overlay opacity",
            min_value=0.1,
            max_value=0.9,
            value=0.45,
            step=0.05,
            key="inspect_alpha_slider",
        )

        source_mode = st.segmented_control(
            "Image source",
            options=["Test Set Sample", "Upload Image"],
            default="Test Set Sample",
            key="inspect_source_mode",
        )

        pil_image: Optional[Image.Image] = None
        image_caption = ""
        ground_truth_label: Optional[str] = None

        if source_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Upload product image",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                key="inspect_file_uploader",
            )
            if uploaded is not None:
                pil_image = Image.open(uploaded).convert("RGB")
                image_caption = uploaded.name
        else:
            if category not in available_categories:
                st.info(f"Dataset files for `{category}` are not on disk.")
            else:
                test_ds = MVTecDataset(
                    category,
                    split="test",
                    image_size=detector.config.image_size,
                    dataset_root=DATASET_ROOT,
                )
                sample_labels = [
                    f"[{i:02d}] {s.defect_type} / {s.image_path.name}"
                    for i, s in enumerate(test_ds.samples)
                ]
                chosen_idx = st.selectbox(
                    "Choose test sample",
                    options=list(range(len(sample_labels))),
                    format_func=lambda idx: sample_labels[idx],
                    key="inspect_sample_select",
                )
                rec = test_ds.samples[chosen_idx]
                pil_image = Image.open(rec.image_path).convert("RGB")
                image_caption = f"{rec.defect_type} / {rec.image_path.name}"
                ground_truth_label = "Normal" if rec.label == 0 else f"Defective ({rec.defect_type})"

with view_col:
    if pil_image is None:
        with st.container(border=True):
            st.info(
                "Select a test sample or upload an image on the left to run inspection.",
                icon=":material/info:",
            )
        st.stop()

    result = detector.predict_pil(pil_image, threshold_override=threshold)
    heatmap_rgb = create_heatmap(result["anomaly_map"])
    overlay_rgb = create_overlay(result["resized_rgb"], heatmap_rgb, alpha=overlay_alpha)
    pred_mask_vis = create_binary_mask(result["anomaly_map"], threshold)

    # Verdict header card
    with st.container(border=True):
        v1, v2, v3, v4 = st.columns([1.1, 1.0, 1.0, 1.0])
        with v1:
            st.caption("Inspection Verdict")
            if result["is_anomalous"]:
                st.badge("ANOMALOUS", icon=":material/error:", color="orange")
            else:
                st.badge("NORMAL", icon=":material/check_circle:", color="green")
            if ground_truth_label:
                st.caption(f"Ground truth: {ground_truth_label}")
        with v2:
            score_delta = result["anomaly_score"] - threshold
            st.metric(
                "Anomaly Score",
                f"{result['anomaly_score']:.4f}",
                delta=f"{score_delta:+.4f} vs thresh",
                delta_color="inverse",
            )
        with v3:
            st.metric("Active Threshold", f"{threshold:.4f}")
        with v4:
            defect_pct = float((pred_mask_vis > 0).mean() * 100.0)
            st.metric("Flagged Area", f"{defect_pct:.2f}%")

    # 2x2 Visual Grid
    r1_c1, r1_c2 = st.columns(2, gap="small")
    with r1_c1:
        with st.container(border=True):
            st.image(
                result["resized_rgb"],
                caption=f"Original Input ({image_caption})",
                width="stretch",
            )
    with r1_c2:
        with st.container(border=True):
            st.image(
                overlay_rgb,
                caption="Defect Localization Overlay",
                width="stretch",
            )

    r2_c1, r2_c2 = st.columns(2, gap="small")
    with r2_c1:
        with st.container(border=True):
            st.image(
                heatmap_rgb,
                caption="PatchCore Anomaly Heatmap",
                width="stretch",
            )
    with r2_c2:
        with st.container(border=True):
            st.image(
                pred_mask_vis,
                caption="Predicted Binary Defect Mask",
                width="stretch",
            )

    # Downloadable overlay
    buf = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buf, format="PNG")
    st.download_button(
        "Download Localization Overlay (PNG)",
        data=buf.getvalue(),
        file_name=f"{category}_inspection_overlay.png",
        mime="image/png",
        icon=":material/download:",
    )
