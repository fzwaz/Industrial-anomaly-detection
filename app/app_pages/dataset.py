"""MVTec AD Dataset Explorer page."""

import pandas as pd
import streamlit as st
from PIL import Image

from app.ui_helpers import (
    discover_categories_cached,
    get_category_stats_cached,
    render_page_banner,
)
from src.config import DATASET_ROOT
from src.dataset import MVTecDataset

render_page_banner(
    eyebrow="MVTEC AD EXPLORER",
    title="Dataset & Ground-Truth Inspector",
    subtitle="Inspect normal training references, defective test categories, image resolutions, and pixel-level ground-truth masks.",
)

available_categories = discover_categories_cached()
if not available_categories:
    st.error(
        f"No categories found in `{DATASET_ROOT}`.",
        icon=":material/error:",
    )
    st.stop()

category = st.selectbox(
    "Select category",
    options=available_categories,
    index=available_categories.index(st.session_state["selected_category"])
    if st.session_state["selected_category"] in available_categories
    else 0,
    key="dataset_category_select",
)
st.session_state["selected_category"] = category

stats = get_category_stats_cached(category)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Train (Normal)", str(stats["train_good_count"]), border=True)
c2.metric("Test (Normal)", str(stats["test_good_count"]), border=True)
c3.metric("Test (Defective)", str(stats["test_defect_count"]), border=True)
dims = stats["original_image_size"]
c4.metric(
    "Original Size",
    f"{dims[0]} × {dims[1]}" if dims else "N/A",
    border=True,
)

df_counts = pd.DataFrame(
    [{"Subset": k, "Images": v} for k, v in stats["defect_types"].items()]
)

col_chart, col_table = st.columns([1.4, 1.0], gap="medium")
with col_chart:
    with st.container(border=True):
        st.subheader("Test Split Distribution")
        st.bar_chart(df_counts.set_index("Subset"), width="stretch")
with col_table:
    with st.container(border=True):
        st.subheader("Subset Counts")
        st.dataframe(df_counts, hide_index=True, width="stretch")

train_ds = MVTecDataset(category, split="train", image_size=256, dataset_root=DATASET_ROOT)
test_ds = MVTecDataset(category, split="test", image_size=256, dataset_root=DATASET_ROOT)

defect_options = sorted({s.defect_type for s in test_ds.samples if s.label == 1})
selected_defect = (
    st.segmented_control(
        "Defect type preview",
        options=defect_options,
        default=defect_options[0],
        key="dataset_defect_preview",
    )
    if defect_options
    else None
)

col_n, col_d, col_m = st.columns(3, gap="small")
if len(train_ds) > 0:
    with col_n:
        with st.container(border=True):
            with Image.open(train_ds.samples[0].image_path) as norm_img:
                st.image(
                    norm_img.convert("RGB"),
                    caption=f"Normal Train Sample ({norm_img.size[0]}×{norm_img.size[1]})",
                    width="stretch",
                )

if selected_defect:
    matching = [s for s in test_ds.samples if s.defect_type == selected_defect]
    if matching:
        rec = matching[0]
        with col_d:
            with st.container(border=True):
                with Image.open(rec.image_path) as def_img:
                    st.image(
                        def_img.convert("RGB"),
                        caption=f"Defective: {selected_defect} ({def_img.size[0]}×{def_img.size[1]})",
                        width="stretch",
                    )
        with col_m:
            with st.container(border=True):
                if rec.mask_path and rec.mask_path.exists():
                    with Image.open(rec.mask_path) as m_img:
                        st.image(
                            m_img,
                            caption=f"Ground Truth Mask ({m_img.size[0]}×{m_img.size[1]}, {m_img.mode})",
                            width="stretch",
                        )
                else:
                    st.info("No ground-truth mask for this sample.")
