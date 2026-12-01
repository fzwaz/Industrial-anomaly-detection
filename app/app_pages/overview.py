"""Executive Overview & Hero page for AegisVision AI."""

import streamlit as st

from app.ui_helpers import (
    discover_categories_cached,
    get_cached_eval_metrics,
    get_category_stats_cached,
    get_detector,
    get_device_info_cached,
    list_saved_models_cached,
)
from src.config import MVTEC_CATEGORIES

available_categories = discover_categories_cached()
saved_models = list_saved_models_cached()
category = st.session_state["selected_category"]
detector = get_detector(category)
device_info = get_device_info_cached()
eval_metrics = get_cached_eval_metrics(category)

try:
    stats = (
        get_category_stats_cached(category)
        if category in available_categories
        else None
    )
except Exception:
    stats = None

is_ready = bool(detector and detector.is_fitted)
status_dot = "#10B981" if is_ready else "#F59E0B"
status_label = "PRODUCTION MODEL READY" if is_ready else "TRAINING REQUIRED"
gpu_label = (
    f"{device_info['device_name']} ({device_info['vram_gb']} GB VRAM)"
    if device_info["cuda_available"]
    else "CPU Fallback Runtime"
)
img_auroc_str = (
    f"{eval_metrics['image_auroc']:.4f}"
    if eval_metrics and eval_metrics.get("image_auroc") is not None
    else "—"
)
pix_auroc_str = (
    f"{eval_metrics['pixel_auroc']:.4f}"
    if eval_metrics and eval_metrics.get("pixel_auroc") is not None
    else "—"
)
bank_str = f"{len(detector.memory_bank):,}" if is_ready else "0"
thresh_str = f"{detector.threshold:.4f}" if is_ready else "—"

# Enterprise Hero Section
st.html(
    f"""
    <div style="
        position: relative;
        overflow: hidden;
        background: radial-gradient(circle at 85% 20%, rgba(59, 130, 246, 0.16) 0%, transparent 48%),
                    radial-gradient(circle at 10% 90%, rgba(249, 115, 22, 0.10) 0%, transparent 40%),
                    linear-gradient(135deg, #111827 0%, #0B0F17 100%);
        border: 1px solid #242E42;
        border-radius: 14px;
        padding: 34px 36px;
        margin-bottom: 20px;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    ">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: stretch; gap: 28px;">
            <div style="flex: 1.55; min-width: 300px;">
                <div style="
                    display: inline-flex;
                    align-items: center;
                    gap: 8px;
                    background: rgba(15, 23, 42, 0.85);
                    border: 1px solid #2D3A54;
                    border-radius: 999px;
                    padding: 5px 14px;
                    margin-bottom: 18px;
                    font-family: 'JetBrains Mono', monospace;
                    font-size: 11px;
                    font-weight: 600;
                    letter-spacing: 0.08em;
                    color: #CBD5E1;
                ">
                    <span style="width: 8px; height: 8px; border-radius: 50%; background: {status_dot}; display: inline-block;"></span>
                    AEGISVISION AI &nbsp;|&nbsp; {status_label}
                </div>

                <h1 style="
                    font-size: 36px;
                    font-weight: 700;
                    line-height: 1.15;
                    letter-spacing: -0.03em;
                    color: #F8FAFC;
                    margin: 0 0 14px 0;
                ">
                    Zero-Defect Visual Inspection.<br/>
                    <span style="background: linear-gradient(90deg, #60A5FA 0%, #38BDF8 55%, #FB923C 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                        Explainable Pixel Localization.
                    </span>
                </h1>

                <p style="
                    font-size: 15px;
                    line-height: 1.6;
                    color: #94A3B8;
                    max-width: 620px;
                    margin: 0 0 20px 0;
                ">
                    Unsupervised industrial anomaly detection powered by a frozen <strong style="color:#E2E8F0;">ResNet18</strong>
                    multi-scale feature extractor and a <strong style="color:#E2E8F0;">PatchCore-inspired</strong> coreset memory bank.
                    Trained exclusively on normal samples—no labeled defect data required.
                </p>

                <div style="display: flex; flex-wrap: wrap; gap: 10px;">
                    <span style="background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.35); color: #93C5FD; padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 500;">
                        ⚡ {gpu_label}
                    </span>
                    <span style="background: rgba(16,185,129,0.10); border: 1px solid rgba(16,185,129,0.35); color: #6EE7B7; padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 500;">
                        🎯 Active Line: {category.replace('_', ' ').title()}
                    </span>
                    <span style="background: rgba(249,115,22,0.10); border: 1px solid rgba(249,115,22,0.35); color: #FDBA74; padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 500;">
                        🧠 384-D Spatial Embeddings
                    </span>
                </div>
            </div>

            <div style="
                flex: 1;
                min-width: 260px;
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid #263248;
                border-radius: 12px;
                padding: 20px 22px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            ">
                <div style="
                    font-family: 'JetBrains Mono', monospace;
                    font-size: 11px;
                    letter-spacing: 0.1em;
                    color: #64748B;
                    text-transform: uppercase;
                    margin-bottom: 14px;
                    border-bottom: 1px solid #1E293B;
                    padding-bottom: 8px;
                ">LIVE MODEL TELEMETRY</div>

                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px;">
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; margin-bottom: 2px;">IMAGE AUROC</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 22px; font-weight: 700; color: #60A5FA;">{img_auroc_str}</div>
                    </div>
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; margin-bottom: 2px;">PIXEL AUROC</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 22px; font-weight: 700; color: #FB923C;">{pix_auroc_str}</div>
                    </div>
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; margin-bottom: 2px;">CORESET PATCHES</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 600; color: #F1F5F9;">{bank_str}</div>
                    </div>
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; margin-bottom: 2px;">THRESHOLD</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 600; color: #F1F5F9;">{thresh_str}</div>
                    </div>
                </div>

                <div style="
                    margin-top: 16px;
                    padding-top: 12px;
                    border-top: 1px solid #1E293B;
                    font-size: 12px;
                    color: #64748B;
                    display: flex;
                    justify-content: space-between;
                ">
                    <span>Backbone: ResNet18</span>
                    <span>PyTorch {device_info['pytorch_version']}</span>
                </div>
            </div>
        </div>
    </div>
    """
)

# Quick Action Launchpad
act1, act2, act3, act4 = st.columns(4, gap="small")
with act1:
    st.page_link(
        "app_pages/inspect.py",
        label="Launch Live Inspection",
        icon=":material/search_check:",
        width="stretch",
    )
with act2:
    st.page_link(
        "app_pages/evaluation.py",
        label="View Benchmark Metrics",
        icon=":material/analytics:",
        width="stretch",
    )
with act3:
    st.page_link(
        "app_pages/train.py",
        label="Memory Bank Studio",
        icon=":material/model_training:",
        width="stretch",
    )
with act4:
    st.page_link(
        "app_pages/dataset.py",
        label="Explore MVTec Dataset",
        icon=":material/photo_library:",
        width="stretch",
    )

# Primary KPI strip
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric(
        "Normal Reference Samples",
        value=stats["train_good_count"] if stats else "N/A",
        delta="train/good split" if stats else None,
        delta_color="off",
        border=True,
    )
with c2:
    st.metric(
        "Held-Out Test Samples",
        value=stats["test_total_count"] if stats else "N/A",
        delta=(
            f"{stats['test_defect_count']} defective · {stats['test_good_count']} normal"
            if stats
            else None
        ),
        delta_color="off",
        border=True,
    )
with c3:
    st.metric(
        "Active Categories",
        value=f"{len(available_categories)} / {len(MVTEC_CATEGORIES)}",
        delta=", ".join(available_categories) if available_categories else "None",
        delta_color="off",
        border=True,
    )
with c4:
    st.metric(
        "Saved Checkpoints",
        value=len(saved_models),
        delta=", ".join(saved_models) if saved_models else "None saved",
        delta_color="off",
        border=True,
    )

# 3-Stage Architecture Overview Cards
st.subheader("How It Works")
s1, s2, s3 = st.columns(3, gap="medium")
with s1:
    with st.container(border=True):
        st.badge("01 · FEATURE EXTRACTION", color="blue")
        st.markdown("**Frozen ResNet18 Backbone**")
        st.caption(
            "Extracts multi-scale intermediate feature maps from `layer2` and `layer3` "
            "using ImageNet pretrained weights—preserving fine surface texture and object geometry."
        )
with s2:
    with st.container(border=True):
        st.badge("02 · CORESET MEMORY BANK", color="green")
        st.markdown("**Greedy k-Center Compression**")
        st.caption(
            "Compresses normal `train/good` patch embeddings to 10% representative coverage, "
            "enabling sub-second nearest-neighbor search inside 8 GB GPU VRAM."
        )
with s3:
    with st.container(border=True):
        st.badge("03 · DEFECT LOCALIZATION", color="orange")
        st.markdown("**Pixel-Level Anomaly Heatmaps**")
        st.caption(
            "Scores every spatial patch by Euclidean distance to normal references, upsampling "
            "into smooth heatmaps, overlays, and binary defect masks."
        )
