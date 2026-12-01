"""Model evaluation dashboard (image-level & pixel-level test metrics)."""

import json
from pathlib import Path

import streamlit as st

from app.ui_helpers import discover_categories_cached, get_detector, render_page_banner
from src.config import DATASET_ROOT, RESULTS_DIR
from src.evaluation import evaluate_detector
from src.visualization import plot_confusion_matrix, plot_roc_curves

render_page_banner(
    eyebrow="BENCHMARK & VALIDATION SUITE",
    title="Model Evaluation & Metrics",
    subtitle="Evaluate trained memory banks strictly on held-out test images and human-annotated ground-truth pixel masks.",
)

available_categories = discover_categories_cached()
if not available_categories:
    st.error("No dataset categories found on disk.", icon=":material/error:")
    st.stop()

top_c1, top_c2 = st.columns([1.2, 1.0], vertical_alignment="bottom")
with top_c1:
    category = st.selectbox(
        "Category to evaluate",
        options=available_categories,
        index=available_categories.index(st.session_state["selected_category"])
        if st.session_state["selected_category"] in available_categories
        else 0,
        key="eval_category_select",
    )
    st.session_state["selected_category"] = category

detector = get_detector(category)
if detector is None or not detector.is_fitted:
    st.warning(
        f"No trained memory bank found for `{category}`. Train one on the **Train** page first.",
        icon=":material/warning:",
    )
    st.stop()

with top_c2:
    run_eval = st.button(
        "Run Test-Set Evaluation",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    )

eval_cache = st.session_state["eval_results"]

if run_eval:
    prog = st.progress(0.0)
    status = st.empty()
    res = evaluate_detector(
        detector=detector,
        category=category,
        dataset_root=DATASET_ROOT,
        results_dir=RESULTS_DIR,
        save_visuals=True,
        progress_callback=lambda f, m: (prog.progress(f), status.text(m)),
    )
    eval_cache[category] = res
    st.success(
        f"Evaluation complete. Results saved to `{res['metrics_path']}`.",
        icon=":material/check_circle:",
    )

res = eval_cache.get(category)
if res is None:
    saved_json = RESULTS_DIR / category / "evaluation_metrics.json"
    if saved_json.exists():
        with open(saved_json, encoding="utf-8") as f:
            res = json.load(f)
        st.info(
            "Loaded cached evaluation metrics from disk. Click **Run Test-Set Evaluation** to refresh live.",
            icon=":material/info:",
        )
    else:
        st.info(
            "Click **Run Test-Set Evaluation** to compute image-level and pixel-level metrics.",
            icon=":material/info:",
        )
        st.stop()

st.subheader("Image-Level Classification")
i1, i2, i3, i4 = st.columns(4)
i1.metric(
    "Image AUROC",
    f"{res['image_auroc']:.4f}" if res["image_auroc"] is not None else "N/A",
    border=True,
)
i2.metric("Image Precision", f"{res['image_precision']:.4f}", border=True)
i3.metric("Image Recall", f"{res['image_recall']:.4f}", border=True)
i4.metric("Image F1-Score", f"{res['image_f1']:.4f}", border=True)

st.subheader("Pixel-Level Localization")
p1, p2, p3, p4 = st.columns(4)
p1.metric(
    "Pixel AUROC",
    f"{res['pixel_auroc']:.4f}" if res["pixel_auroc"] is not None else "N/A",
    border=True,
)
p2.metric("Pixel Precision", f"{res['pixel_precision']:.4f}", border=True)
p3.metric("Pixel Recall", f"{res['pixel_recall']:.4f}", border=True)
p4.metric("Pixel F1-Score", f"{res['pixel_f1']:.4f}", border=True)

st.caption(
    f"Evaluated on **{res['test_total_images']}** test images "
    f"({res['normal_images']} normal, {res['anomalous_images']} anomalous) | "
    f"Threshold: `{res['threshold']:.4f}`"
)

col_cm, col_roc = st.columns(2, gap="medium")
with col_cm:
    with st.container(border=True):
        fig_cm = plot_confusion_matrix(res["confusion_matrix"])
        st.pyplot(fig_cm, width="stretch")

with col_roc:
    with st.container(border=True):
        if "image_roc" in res and "pixel_roc" in res:
            fig_roc = plot_roc_curves(res["image_roc"], res["pixel_roc"])
            st.pyplot(fig_roc, width="stretch")
        else:
            st.info(
                "Click **Run Test-Set Evaluation** to generate live ROC curves.",
                icon=":material/show_chart:",
            )

visuals = [v for v in res.get("saved_visuals", []) if Path(v).exists()]
if visuals:
    st.subheader("Sample Predictions vs Ground Truth")
    for vis_path in visuals[:6]:
        with st.container(border=True):
            st.image(vis_path, caption=Path(vis_path).name, width="stretch")
