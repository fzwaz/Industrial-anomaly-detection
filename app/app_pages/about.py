"""Architecture & Explainable AI reference page."""

import streamlit as st

from app.ui_helpers import render_page_banner

render_page_banner(
    eyebrow="EXPLAINABLE AI ARCHITECTURE",
    title="ResNet18 + PatchCore Pipeline",
    subtitle="End-to-end breakdown of how normal visual representations are indexed and compared for pixel-level defect localization.",
)

with st.container(border=True):
    st.subheader(":material/schema: End-to-End Architecture")
    st.code(
        "Input RGB Image (224×224)\n"
        "  └─▶ Frozen ResNet18 (IMAGENET1K_V1) ──▶ layer2 (28×28×128) + layer3 (14×14×256)\n"
        "        └─▶ Bilinear Upsample + Concat ──▶ 784 Spatial Patch Embeddings (384-D)\n"
        "              ├─▶ [Train] Greedy k-Center Coreset (10%) ──▶ Normal Memory Bank\n"
        "              └─▶ [Test]  Nearest-Neighbor Distance ──▶ Anomaly Score & Heatmap",
        language="text",
    )

col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True):
        st.subheader(":material/layers: 1. Frozen ResNet18 Backbone")
        st.markdown(
            "Uses ImageNet-pretrained weights (`IMAGENET1K_V1`) in `eval()` mode with "
            "`torch.no_grad()`. Intermediate `layer2` and `layer3` preserve spatial geometry "
            "and capture local textures and structural patterns without retraining."
        )
    with st.container(border=True):
        st.subheader(":material/compress: 2. Coreset Memory Bank")
        st.markdown(
            "All `train/good` patch embeddings are compressed via greedy k-center coreset "
            "sampling (e.g., 10%) so the reference bank represents diverse normal appearances "
            "while fitting comfortably inside 8GB GPU VRAM."
        )

with col2:
    with st.container(border=True):
        st.subheader(":material/near_me: 3. Nearest-Neighbor Scoring")
        st.markdown(
            "Each test patch is compared against the normal memory bank using Euclidean "
            "distance. The maximum patch distance across the image defines the **image-level "
            "anomaly score**, compared against a threshold calibrated on held-out normal images."
        )
    with st.container(border=True):
        st.subheader(":material/gradient: 4. Heatmap & Mask Localization")
        st.markdown(
            "The `28×28` patch distance grid is bilinearly upsampled to image resolution, "
            "smoothed with a Gaussian filter, blended as an overlay, and thresholded into a "
            "binary defect mask."
        )
