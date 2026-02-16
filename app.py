"""
Interpretable ML Debugging Dashboard
=====================================
Streamlit application with tabbed layout:

- Single Image Analysis  — predictions, class-specific Grad-CAM, multi-method
  attributions, debug alerts, suspicious predictions.
- Model Comparison       — side-by-side inference from two models.
- Batch Analysis         — ZIP / multi-file upload, sortable results,
  confusion matrix, embedding visualisation.

Sidebar:
- Custom model upload (.pt/.pth checkpoint)

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import os
import tempfile
import zipfile

import matplotlib
matplotlib.use("Agg")

import plotly.graph_objects as go

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
from PIL import Image

# sklearn imports are deferred to point-of-use to avoid libgfortran
# load failures in some conda environments.

from backend.confidence_tracker import ConfidenceTracker
from backend.explanations import (
    generate_gradcam,
    generate_integrated_gradients,
    generate_saliency_map,
    overlay_heatmap,
)
from backend.model_api import GRADCAM_LAYERS, ModelAPI, preprocess_image

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ML Debug Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark-mode state
# ---------------------------------------------------------------------------

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

_dark = st.session_state.dark_mode

# ---------------------------------------------------------------------------
# Custom CSS — light / dark themes via CSS variables
# ---------------------------------------------------------------------------

_THEME_CSS = """
<style>
:root {
    --bg-primary:    %(bg_primary)s;
    --bg-secondary:  %(bg_secondary)s;
    --bg-metric:     %(bg_metric)s;
    --border-color:  %(border_color)s;
    --text-primary:  %(text_primary)s;
    --text-secondary:%(text_secondary)s;
    --table-header:  %(table_header)s;
    --alert-warn-bg: %(alert_warn_bg)s;
    --alert-warn-bd: %(alert_warn_bd)s;
    --alert-warn-fg: %(alert_warn_fg)s;
    --alert-err-bg:  %(alert_err_bg)s;
    --alert-err-bd:  %(alert_err_bd)s;
    --alert-err-fg:  %(alert_err_fg)s;
}
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
h1, h2, h3 { font-family: 'Inter', 'Segoe UI', sans-serif; font-weight: 600; }
div[data-testid="stMetric"] {
    background: var(--bg-metric);
    border: 1px solid var(--border-color);
    border-radius: 8px; padding: 12px 16px;
}
div[data-testid="stMetric"] label { color: var(--text-secondary); font-size: 0.85rem; }
.dataframe th { background-color: var(--table-header) !important; font-weight: 600; }
.alert-box {
    padding: 10px 14px; border-radius: 6px;
    margin-bottom: 8px; font-size: 0.9rem;
}
.alert-warning {
    background: var(--alert-warn-bg);
    border-left: 4px solid var(--alert-warn-bd);
    color: var(--alert-warn-fg);
}
.alert-danger {
    background: var(--alert-err-bg);
    border-left: 4px solid var(--alert-err-bd);
    color: var(--alert-err-fg);
}
</style>
"""

_LIGHT = dict(
    bg_primary="#ffffff", bg_secondary="#f8f9fb", bg_metric="#f8f9fb",
    border_color="#e2e6ea", text_primary="#1a1a2e", text_secondary="#555",
    table_header="#f0f2f5",
    alert_warn_bg="#fff3cd", alert_warn_bd="#ffc107", alert_warn_fg="#856404",
    alert_err_bg="#f8d7da", alert_err_bd="#dc3545", alert_err_fg="#721c24",
)

_DARK = dict(
    bg_primary="#0e1117", bg_secondary="#1a1d26", bg_metric="#1a1d26",
    border_color="#2d3140", text_primary="#e0e0e0", text_secondary="#9ca3af",
    table_header="#1f2335",
    alert_warn_bg="#3b3210", alert_warn_bd="#d4a017", alert_warn_fg="#f5d87e",
    alert_err_bg="#3b1015", alert_err_bd="#e74c3c", alert_err_fg="#f5a5a5",
)

st.markdown(_THEME_CSS % (_DARK if _dark else _LIGHT), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def _init_state():
    if "model_api" not in st.session_state:
        st.session_state.model_api = ModelAPI()
    if "tracker" not in st.session_state:
        st.session_state.tracker = ConfidenceTracker()
    if "prediction_count" not in st.session_state:
        st.session_state.prediction_count = 0
    if "compare_model" not in st.session_state:
        st.session_state.compare_model = None

# Plotly theming helper
def _plotly_layout(**overrides):
    """Return a Plotly layout dict respecting the current theme."""
    if _dark:
        base = dict(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1d26",
            font_color="#e0e0e0",
            xaxis=dict(gridcolor="#2d3140"),
            yaxis=dict(gridcolor="#2d3140"),
        )
    else:
        base = dict(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
            font_color="#1a1a2e",
            xaxis=dict(gridcolor="#e2e6ea"),
            yaxis=dict(gridcolor="#e2e6ea"),
        )
    base.update(overrides)
    return base

# Matplotlib theming helper
def _mpl_style():
    if _dark:
        return {"figure.facecolor": "#0e1117", "axes.facecolor": "#1a1d26",
                "axes.edgecolor": "#2d3140", "text.color": "#e0e0e0",
                "axes.labelcolor": "#e0e0e0", "xtick.color": "#9ca3af",
                "ytick.color": "#9ca3af", "grid.color": "#2d3140"}
    return {}


_init_state()

model_api: ModelAPI = st.session_state.model_api
tracker: ConfidenceTracker = st.session_state.tracker

# ---------------------------------------------------------------------------
# Sidebar — Custom Model Upload + Model Selection
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Model Configuration")

    # --- Dark Mode Toggle ---
    dark_toggle = st.toggle("Dark mode", value=st.session_state.dark_mode, key="dark_toggle")
    if dark_toggle != st.session_state.dark_mode:
        st.session_state.dark_mode = dark_toggle
        st.rerun()

    st.divider()

    model_source = st.radio(
        "Model source",
        ["Pretrained (ImageNet)", "Custom checkpoint (.pt/.pth)"],
        index=0,
    )

    if model_source == "Pretrained (ImageNet)":
        arch = st.selectbox("Architecture", ["resnet18", "resnet50", "vgg16"], index=0)
        if arch != st.session_state.model_api.arch_name:
            with st.spinner(f"Loading {arch}..."):
                st.session_state.model_api = ModelAPI.from_pretrained(arch)
                model_api = st.session_state.model_api
            st.success(f"Loaded {arch}")
    else:
        arch = st.selectbox("Architecture", ["resnet18", "resnet50", "vgg16"], index=0, key="custom_arch")
        num_classes = st.number_input("Number of classes", min_value=2, value=1000, step=1)
        ckpt_file = st.file_uploader("Upload checkpoint", type=["pt", "pth"])
        labels_file = st.file_uploader("Upload labels JSON (optional)", type=["json"])

        if ckpt_file is not None:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                tmp.write(ckpt_file.read())
                tmp_path = tmp.name

            custom_labels = None
            if labels_file is not None:
                import json
                custom_labels = json.loads(labels_file.read().decode())

            try:
                with st.spinner("Loading custom model..."):
                    st.session_state.model_api = ModelAPI.from_checkpoint(
                        tmp_path, arch_name=arch, num_classes=num_classes, labels=custom_labels
                    )
                    model_api = st.session_state.model_api
                st.success(f"Loaded custom {arch} ({num_classes} classes)")
            except Exception as e:
                st.error(f"Failed to load checkpoint: {e}")
            finally:
                os.unlink(tmp_path)

    st.divider()
    st.caption(f"Active model: {st.session_state.model_api.arch_name}")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Interpretable ML Debugging Dashboard")
st.caption("Inspect predictions, attributions, confidence drift, and batch analysis.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_single, tab_compare, tab_batch = st.tabs(
    ["Single Image Analysis", "Model Comparison", "Batch Analysis"]
)

# =========================================================================
# TAB 1 — Single Image Analysis
# =========================================================================

with tab_single:
    left_col, right_col = st.columns([1, 1], gap="large")

    uploaded_file = None
    original_image = None
    input_tensor = None
    pred_idx = None
    proba = None
    top_k = None

    with left_col:
        st.subheader("Input and Prediction")

        uploaded_file = st.file_uploader(
            "Upload an image (JPG / PNG)",
            type=["jpg", "jpeg", "png", "webp"],
            key="single_upload",
        )

        ground_truth = st.text_input(
            "Ground-truth label (optional, for drift tracking)",
            value="",
            help="Enter the true class name to track correctness.",
        )

        if uploaded_file is not None:
            original_image = Image.open(uploaded_file).convert("RGB")
            st.image(original_image, caption="Uploaded Image", width="stretch")

            input_tensor = preprocess_image(original_image)
            pred_idx = model_api.predict(input_tensor)
            proba = model_api.predict_proba(input_tensor)
            confidence = float(proba[pred_idx])
            pred_label = model_api.get_label(pred_idx)

            metric_cols = st.columns(2)
            with metric_cols[0]:
                st.metric("Predicted Label", pred_label)
            with metric_cols[1]:
                st.metric("Confidence", f"{confidence:.2%}")

            top_k = model_api.get_top_k(input_tensor, k=5)
            with st.expander("Top-5 Predictions"):
                for rank, (label, prob) in enumerate(top_k, 1):
                    st.text(f"{rank}. {label}: {prob:.4f}")

            correct = (
                pred_label.lower().strip() == ground_truth.lower().strip()
                if ground_truth.strip()
                else True
            )
            st.session_state.prediction_count += 1
            tracker.update(
                confidence=confidence,
                correct=correct,
                label=pred_label,
                ground_truth=ground_truth.strip(),
            )

    with right_col:
        st.subheader("Attribution Map")

        if input_tensor is not None and original_image is not None:
            # --- Feature 1: Class-specific Grad-CAM ---
            top_k_for_select = top_k or model_api.get_top_k(input_tensor, k=5)
            class_options = {f"{lbl} ({p:.2%})": idx for idx, (lbl, p) in
                            enumerate([
                                (model_api.get_label(int(i)), float(proba[i]))
                                for i in proba.argsort()[::-1][:5]
                            ])}
            class_indices = list(proba.argsort()[::-1][:5])

            selected_display = st.selectbox(
                "Target class for attribution",
                list(class_options.keys()),
                index=0,
            )
            target_cls = int(class_indices[class_options[selected_display]])

            # --- Feature 2: Multiple explanation methods ---
            method = st.radio(
                "Explanation method",
                ["Grad-CAM", "Saliency Map", "Integrated Gradients"],
                horizontal=True,
            )

            model = model_api.model
            model.eval()
            gradcam_layer = model_api.get_gradcam_layer()

            if method == "Grad-CAM":
                heatmap = generate_gradcam(model, input_tensor, target_class=target_cls, target_layer_name=gradcam_layer)
                title = "Grad-CAM"
            elif method == "Saliency Map":
                heatmap = generate_saliency_map(model, input_tensor, target_class=target_cls)
                title = "Saliency Map"
            else:
                heatmap = generate_integrated_gradients(model, input_tensor, target_class=target_cls, steps=30)
                title = "Integrated Gradients"

            # --- Side-by-side original vs. overlay with alpha slider ---
            alpha = st.slider(
                "Overlay opacity", min_value=0.0, max_value=1.0,
                value=0.5, step=0.05, key="alpha_slider",
            )
            overlay = overlay_heatmap(heatmap, original_image, alpha=alpha)

            side_l, side_r = st.columns(2, gap="small")
            with side_l:
                st.image(original_image, caption="Original", width="stretch")
            with side_r:
                import cv2
                # Resize original to match overlay dims for comparison
                img_resized = cv2.resize(
                    np.array(original_image.convert("RGB")),
                    (overlay.shape[1], overlay.shape[0]),
                )
                with plt.rc_context(_mpl_style()):
                    fig_cam, ax_cam = plt.subplots(figsize=(5, 5))
                    ax_cam.imshow(overlay)
                    ax_cam.axis("off")
                    ax_cam.set_title(
                        f"{title} — {model_api.get_label(target_cls)}",
                        fontsize=11, fontweight="bold", pad=8,
                    )
                    fig_cam.tight_layout()
                    st.pyplot(fig_cam, width="stretch")
                    plt.close(fig_cam)
        else:
            st.info("Upload an image to generate attribution maps.")

        # Confidence History — interactive Plotly chart
        st.subheader("Confidence History")
        history = tracker.get_history()
        if history:
            steps = [h["step"] for h in history]
            confs = [h["confidence"] for h in history]
            correctness = [h["correct"] for h in history]
            labels_hist = [h["label"] for h in history]
            colors_pts = ["#27ae60" if c else "#e74c3c" for c in correctness]

            fig_plotly = go.Figure()

            # Trend line
            fig_plotly.add_trace(go.Scatter(
                x=steps, y=confs, mode="lines",
                line=dict(color="#3498db", width=2),
                name="Confidence", hoverinfo="skip",
            ))

            # Correct predictions
            correct_idx = [i for i, c in enumerate(correctness) if c]
            fig_plotly.add_trace(go.Scatter(
                x=[steps[i] for i in correct_idx],
                y=[confs[i] for i in correct_idx],
                mode="markers",
                marker=dict(color="#27ae60", size=9, line=dict(width=1, color="white")),
                name="Correct",
                text=[f"Step {steps[i]}<br>Label: {labels_hist[i]}<br>Conf: {confs[i]:.2%}" for i in correct_idx],
                hovertemplate="%{text}<extra></extra>",
            ))

            # Incorrect predictions
            wrong_idx = [i for i, c in enumerate(correctness) if not c]
            if wrong_idx:
                fig_plotly.add_trace(go.Scatter(
                    x=[steps[i] for i in wrong_idx],
                    y=[confs[i] for i in wrong_idx],
                    mode="markers",
                    marker=dict(color="#e74c3c", size=9, symbol="x",
                                line=dict(width=1, color="white")),
                    name="Incorrect",
                    text=[f"Step {steps[i]}<br>Label: {labels_hist[i]}<br>Conf: {confs[i]:.2%}" for i in wrong_idx],
                    hovertemplate="%{text}<extra></extra>",
                ))

            fig_plotly.update_layout(
                **_plotly_layout(),
                height=280,
                margin=dict(l=40, r=20, t=35, b=35),
                title=dict(text="Prediction Confidence Over Time", font_size=13),
                xaxis_title="Step",
                yaxis_title="Confidence",
                yaxis_range=[-0.05, 1.05],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="closest",
            )

            st.plotly_chart(fig_plotly, use_container_width=True)

            stats_cols = st.columns(2)
            with stats_cols[0]:
                avg = tracker.rolling_average()
                st.metric("Rolling Avg", f"{avg:.2%}" if avg is not None else "N/A")
            with stats_cols[1]:
                var = tracker.rolling_variance()
                st.metric("Rolling Var", f"{var:.4f}" if var is not None else "N/A")
        else:
            st.info("Confidence history will appear after you upload images.")

    # Debug Alerts + Suspicious Predictions
    st.divider()
    alert_col, table_col = st.columns([1, 2], gap="large")

    with alert_col:
        st.subheader("Debug Alerts")
        if input_tensor is not None:
            alerts = tracker.detect_anomaly()
            if alerts:
                for a in alerts:
                    css_cls = "alert-danger" if "WRONG" in a.upper() else "alert-warning"
                    st.markdown(f'<div class="alert-box {css_cls}">{a}</div>', unsafe_allow_html=True)
            else:
                st.success("No anomalies detected.")
        else:
            st.info("Alerts appear after predictions.")

    with table_col:
        st.subheader("Suspicious Predictions")
        suspicious = tracker.get_suspicious()
        if suspicious:
            df = pd.DataFrame(suspicious)
            df.columns = ["Step", "Confidence", "Correct", "Label", "Reason"]

            def _hl(row):
                return ["background-color: #fce4e4"] * len(row) if not row["Correct"] else [""] * len(row)

            st.dataframe(
                df.style.apply(_hl, axis=1).format({"Confidence": "{:.2%}"}),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No suspicious predictions yet.")


# =========================================================================
# TAB 2 — Model Comparison
# =========================================================================

with tab_compare:
    st.subheader("Side-by-Side Model Comparison")

    comp_cols = st.columns(2)
    with comp_cols[0]:
        arch_a = st.selectbox("Model A", ["resnet18", "resnet50", "vgg16"], index=0, key="comp_a")
    with comp_cols[1]:
        arch_b = st.selectbox("Model B", ["resnet18", "resnet50", "vgg16"], index=1, key="comp_b")

    comp_file = st.file_uploader("Upload image for comparison", type=["jpg", "jpeg", "png", "webp"], key="comp_upload")

    if comp_file is not None:
        comp_image = Image.open(comp_file).convert("RGB")
        comp_tensor = preprocess_image(comp_image)

        # Load both models (cached in session state)
        @st.cache_resource
        def _load_model(arch: str) -> ModelAPI:
            return ModelAPI.from_pretrained(arch)

        model_a = _load_model(arch_a)
        model_b = _load_model(arch_b)

        col_a, col_b = st.columns(2, gap="large")

        for col, m, name in [(col_a, model_a, arch_a), (col_b, model_b, arch_b)]:
            with col:
                st.markdown(f"**{name.upper()}**")
                pred = m.predict(comp_tensor)
                prob = m.predict_proba(comp_tensor)
                conf = float(prob[pred])
                label = m.get_label(pred)

                st.metric("Prediction", label)
                st.metric("Confidence", f"{conf:.2%}")

                top5 = m.get_top_k(comp_tensor, k=5)
                with st.expander("Top-5"):
                    for r, (l, p) in enumerate(top5, 1):
                        st.text(f"{r}. {l}: {p:.4f}")

                # Grad-CAM
                gc_layer = GRADCAM_LAYERS.get(name, "layer4")
                hm = generate_gradcam(m.model, comp_tensor, target_class=pred, target_layer_name=gc_layer)
                ov = overlay_heatmap(hm, comp_image)
                with plt.rc_context(_mpl_style()):
                    fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(ov)
                ax.axis("off")
                ax.set_title(f"Grad-CAM ({name})", fontsize=10, fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        # Highlight disagreement
        pred_a = model_a.get_label(model_a.predict(comp_tensor))
        pred_b = model_b.get_label(model_b.predict(comp_tensor))
        if pred_a != pred_b:
            st.warning(f"Models DISAGREE: {arch_a} predicts '{pred_a}', {arch_b} predicts '{pred_b}'")
        else:
            st.success(f"Models agree: both predict '{pred_a}'")


# =========================================================================
# TAB 3 — Batch Analysis
# =========================================================================

with tab_batch:
    st.subheader("Batch Image Analysis")

    batch_files = st.file_uploader(
        "Upload images or a ZIP archive",
        type=["jpg", "jpeg", "png", "webp", "zip"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    batch_gt = st.text_input(
        "Ground-truth label for entire batch (optional)",
        value="",
        key="batch_gt",
        help="If all images share the same class, enter it here.",
    )

    if batch_files:
        # Expand ZIPs
        images: list[tuple[str, Image.Image]] = []
        for f in batch_files:
            if f.name.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(f.read())) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            img_data = zf.read(name)
                            img = Image.open(io.BytesIO(img_data)).convert("RGB")
                            images.append((os.path.basename(name), img))
            else:
                img = Image.open(f).convert("RGB")
                images.append((f.name, img))

        if images:
            st.info(f"Processing {len(images)} images...")
            progress = st.progress(0)

            results = []
            embeddings = []
            batch_tracker = ConfidenceTracker()

            for idx, (fname, img) in enumerate(images):
                tensor = preprocess_image(img)
                pred = model_api.predict(tensor)
                prob = model_api.predict_proba(tensor)
                conf = float(prob[pred])
                label = model_api.get_label(pred)
                emb = model_api.extract_embedding(tensor)

                correct = (
                    label.lower().strip() == batch_gt.lower().strip()
                    if batch_gt.strip()
                    else True
                )
                batch_tracker.update(
                    confidence=conf, correct=correct,
                    label=label, ground_truth=batch_gt.strip(),
                )
                embeddings.append(emb)
                results.append({
                    "Filename": fname,
                    "Predicted Label": label,
                    "Confidence": conf,
                    "Ground Truth": batch_gt.strip() or "N/A",
                    "Correct": correct,
                })
                progress.progress((idx + 1) / len(images))

            progress.empty()
            df_batch = pd.DataFrame(results)

            # Sortable results table
            st.subheader("Results")
            sort_col = st.selectbox("Sort by", ["Confidence", "Predicted Label", "Filename"], index=0)
            ascending = st.checkbox("Ascending", value=True)
            df_sorted = df_batch.sort_values(sort_col, ascending=ascending)

            def _hl_batch(row):
                if not row["Correct"]:
                    return ["background-color: #fce4e4"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df_sorted.style.apply(_hl_batch, axis=1).format({"Confidence": "{:.2%}"}),
                width="stretch",
                hide_index=True,
            )

            # Summary metrics
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Total Images", len(results))
            with m2:
                avg_conf = df_batch["Confidence"].mean()
                st.metric("Avg Confidence", f"{avg_conf:.2%}")
            with m3:
                if batch_gt.strip():
                    acc = df_batch["Correct"].mean()
                    st.metric("Accuracy", f"{acc:.2%}")
                else:
                    st.metric("Accuracy", "N/A")

            # --- Feature 6: Confusion Matrix ---
            st.divider()
            cm_col, emb_col = st.columns(2, gap="large")

            with cm_col:
                st.subheader("Confusion Matrix")
                true_labels, pred_labels = batch_tracker.get_confusion_data()
                if true_labels and len(set(true_labels + pred_labels)) > 1:
                    from sklearn.metrics import confusion_matrix
                    all_labels = sorted(set(true_labels + pred_labels))
                    cm = confusion_matrix(true_labels, pred_labels, labels=all_labels)

                    with plt.rc_context(_mpl_style()):
                        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
                    sns.heatmap(
                        cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=all_labels, yticklabels=all_labels,
                        ax=ax_cm, cbar=False,
                    )
                    ax_cm.set_xlabel("Predicted", fontsize=10)
                    ax_cm.set_ylabel("True", fontsize=10)
                    ax_cm.set_title("Confusion Matrix", fontsize=11, fontweight="bold")
                    fig_cm.tight_layout()
                    st.pyplot(fig_cm, width="stretch")
                    plt.close(fig_cm)

                    # Most confused pairs
                    np.fill_diagonal(cm, 0)
                    if cm.max() > 0:
                        max_idx = np.unravel_index(cm.argmax(), cm.shape)
                        st.warning(
                            f"Most confused pair: '{all_labels[max_idx[0]]}' vs "
                            f"'{all_labels[max_idx[1]]}' ({cm[max_idx]} misclassifications)"
                        )
                elif true_labels:
                    st.info("All predictions match a single class — no confusion to display.")
                else:
                    st.info("Provide ground-truth labels to generate a confusion matrix.")

            # --- Feature 7: Embedding Visualisation ---
            with emb_col:
                st.subheader("Embedding Space (t-SNE)")
                if len(embeddings) >= 3:
                    from sklearn.manifold import TSNE
                    emb_matrix = np.array(embeddings)
                    perplexity = min(30, len(embeddings) - 1)
                    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=500)
                    coords = tsne.fit_transform(emb_matrix)

                    pred_labels_list = [r["Predicted Label"] for r in results]
                    unique_labels = sorted(set(pred_labels_list))
                    cmap = plt.cm.get_cmap("tab10", len(unique_labels))
                    label_to_color = {l: cmap(i) for i, l in enumerate(unique_labels)}
                    colors = [label_to_color[l] for l in pred_labels_list]

                    with plt.rc_context(_mpl_style()):
                        fig_emb, ax_emb = plt.subplots(figsize=(5, 4))
                    for lbl in unique_labels:
                        mask = [l == lbl for l in pred_labels_list]
                        pts = coords[mask]
                        ax_emb.scatter(
                            pts[:, 0], pts[:, 1],
                            label=lbl, s=40, alpha=0.8, edgecolors="white", linewidths=0.5,
                        )
                    ax_emb.set_title("t-SNE Embedding Space", fontsize=11, fontweight="bold")
                    ax_emb.legend(fontsize=7, loc="best", framealpha=0.8)
                    ax_emb.grid(True, alpha=0.2)
                    ax_emb.set_xticks([])
                    ax_emb.set_yticks([])
                    fig_emb.tight_layout()
                    st.pyplot(fig_emb, width="stretch")
                    plt.close(fig_emb)
                else:
                    st.info("Upload at least 3 images for t-SNE embedding visualisation.")

            # Batch anomalies
            st.divider()
            st.subheader("Batch Suspicious Predictions")
            batch_suspicious = batch_tracker.get_suspicious()
            if batch_suspicious:
                df_sus = pd.DataFrame(batch_suspicious)
                df_sus.columns = ["Step", "Confidence", "Correct", "Label", "Reason"]
                st.dataframe(
                    df_sus.style.format({"Confidence": "{:.2%}"}),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success("No suspicious predictions in batch.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    f"Interpretable ML Debug Dashboard | "
    f"{st.session_state.model_api.arch_name} | "
    f"Predictions this session: {st.session_state.prediction_count}"
)
