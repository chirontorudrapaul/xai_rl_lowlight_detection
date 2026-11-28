import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from src.pipeline import FastMaskedEnhancePipeline, detect_and_annotate
from src.state_encoder import LightweightCNNStateEncoder, compute_policy_gradcam

st.set_page_config(
    page_title="XAI-RL Low-Light Object Detection (v5)",
    layout="wide",
)

st.title("Explainable RL for Adaptive Low-Light Enhancement & Object Detection")
st.caption(
    "Lead Author: Chironto Rudra Paul | Co-Authors: Arnob Das, Md. Jahidul Islam (NEUB) — "
    "Single-pass PPO controller (`MobileNetV3-Small` 20D state + 7-action OpenCV bank) "
    "with train-fitted 2-parameter Platt Calibration (`a* = 1.1737`, `b* = 0.2364`) and Grad-CAM."
)


@st.cache_resource
def load_encoder():
    return LightweightCNNStateEncoder()


@st.cache_resource
def load_detector():
    return YOLO("yolov8n.pt")


@st.cache_resource
def load_pipeline(weights_path: str):
    encoder = load_encoder()
    allow_stop = "M1" not in os.path.basename(weights_path)
    max_steps = 2 if not allow_stop else 3
    return FastMaskedEnhancePipeline(
        weights_path=weights_path,
        encoder_model=encoder,
        max_steps=max_steps,
        allow_stop=allow_stop,
    )


ckpt_options = [
    "checkpoints/ppo_M5_seed123.zip",
    "checkpoints/ppo_M5_seed42.zip",
    "checkpoints/ppo_M5_seed999.zip",
    "checkpoints/ppo_M4_seed42.zip",
    "checkpoints/ppo_M1_seed42.zip",
]
available_ckpts = [c for c in ckpt_options if os.path.exists(c)]

with st.sidebar:
    st.header("Inference Controls")
    selected_ckpt = st.selectbox(
        "PPO Policy Checkpoint",
        available_ckpts if available_ckpts else ckpt_options,
    )
    conf_thresh = st.slider("YOLOv8n Confidence Threshold", 0.10, 0.70, 0.25, 0.05)
    use_platt = st.checkbox("Apply 2-Param Platt Scaling (ECE: 0.1300 -> 0.1021)", value=True)
    traffic_only = st.checkbox("Filter to ACDC Traffic Classes Only", value=True)
    show_gradcam = st.checkbox("Compute MobileNetV3 Grad-CAM", value=True)

uploaded = st.file_uploader(
    "Upload a dark, foggy, rainy, or snowy road image (JPG/PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    rgb = np.array(Image.open(uploaded).convert("RGB"))
    encoder = load_encoder()
    detector = load_detector()
    pipe = load_pipeline(selected_ckpt)

    t0 = time.time()
    out = pipe.process(rgb)
    raw_vis, raw_dets = detect_and_annotate(
        out["raw_img"],
        detector,
        conf_thresh=conf_thresh,
        use_platt=False,
        traffic_only=traffic_only,
    )
    enh_vis, enh_dets = detect_and_annotate(
        out["enhanced_img"],
        detector,
        conf_thresh=conf_thresh,
        use_platt=use_platt,
        traffic_only=traffic_only,
    )
    latency_ms = (time.time() - t0) * 1000.0

    traj = " -> ".join(out["trajectory"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PPO Trajectory", traj)
    c2.metric("Raw vs. Enhanced Detections", f"{len(enh_dets)}", f"{len(enh_dets) - len(raw_dets):+d}")
    c3.metric(
        "Mean Luminance",
        f"{out['enh_stats']['luminance']:.3f}",
        f"{out['enh_stats']['luminance'] - out['raw_stats']['luminance']:+.3f}",
    )
    c4.metric("Pipeline Time (CPU/GPU)", f"{latency_ms:.0f} ms")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Raw Input -> YOLOv8n")
        st.image(raw_vis, use_container_width=True)
    with col_right:
        st.subheader(f"XAI-RL Enhanced ({traj}) -> YOLOv8n")
        st.image(enh_vis, use_container_width=True)

    if show_gradcam:
        st.subheader("Explainability: MobileNetV3-Small Grad-CAM Spatial Attention")
        g1, g2 = st.columns(2)
        with g1:
            st.image(
                compute_policy_gradcam(out["raw_img"], encoder),
                caption="Raw Image Grad-CAM",
                use_container_width=True,
            )
        with g2:
            st.image(
                compute_policy_gradcam(out["enhanced_img"], encoder),
                caption="Enhanced Image Grad-CAM",
                use_container_width=True,
            )

    if enh_dets:
        st.subheader("Detected Objects (Raw vs. Platt-Calibrated Confidence)")
        st.dataframe(pd.DataFrame(enh_dets), use_container_width=True)
else:
    st.info("Upload any nighttime or adverse-weather road image above to run live XAI-RL inference.")
    if os.path.exists("results/figures/fig1_dataset_integrity_and_shift_v5.png"):
        st.subheader("Audited v5 Benchmark Figures")
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Dataset Shift", "Confusion Matrix", "Platt Calibration", "Kernel SHAP"]
        )
        with tab1:
            st.image("results/figures/fig1_dataset_integrity_and_shift_v5.png", use_container_width=True)
        with tab2:
            st.image("results/figures/fig2_confusion_matrix_acdc_night_v5.png", use_container_width=True)
        with tab3:
            st.image("results/figures/fig3_calibration_platt_v5.png", use_container_width=True)
        with tab4:
            st.image("results/figures/fig5_shap_stop_attributions_v5.png", use_container_width=True)
