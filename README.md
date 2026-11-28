# Explainable Reinforcement Learning for Adaptive Low-Light Image Enhancement and Robust Object Detection (`v5`)

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/heyboss/cv-project)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://xai-rl-lowlight.streamlit.app)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Official implementation, trained PPO checkpoints, and forensic audit artifacts** for:  
> *"Auditing Explainable Reinforcement Learning for Adaptive Low-Light Enhancement in Adverse-Weather Object Detection: Leakage Hygiene, Calibration, and Cross-Architecture Limits"*  
> **Authors:** Arnob Das, Chironto Rudra Paul, and Md. Jahidul Islam — Department of Computer Science and Engineering, North East University Bangladesh (NEUB), Sylhet, Bangladesh.

<p align="center">
  <img src="results/figures/fig6_gradcam_attention_v5.png" alt="Grad-CAM Spatial Attention Verification" width="95%"/>
</p>

---

## Key Highlights (`v5` Audited Pipeline)

- **Zero-Leakage Dataset Hygiene:** Extracts pixel-grounded COCO-mapped bounding boxes from ACDC (`Night`, `Fog`, `Rain`, `Snow`) and purges **566** overlapping GoPro camera sequences (`GOPR`) plus **17** perceptual near-duplicates (`dHash <= 5`), retaining **390** clean training frames (**381** cached non-empty scenes) with `0` shared sequences and minimum Hamming distance `6/64` bits.
- **Single-Pass Detector-Decoupled RL (`22.45 FPS` on Tesla T4):** Encodes each frame into a 20D state (`MobileNetV3-Small` 8D features + 4D physical quality stats + 1D budget + 7D action mask) over a 7-action OpenCV operator bank with luminance-aware early stopping (`lum < 0.25` dark guard), invoking `YOLOv8n` strictly once after termination.
- **Post-Hoc Confidence Calibration (`-21.5%` Relative ECE):** Train-fitted 2-parameter Platt Scaling (`a* = 1.1737`, `b* = 0.2364`) reduces 10-bin Expected Calibration Error on held-out ACDC Night detections from **`0.1300` to `0.1021`**.
- **Full Explainability & Reproducibility Suite:** Includes Kernel SHAP `STOP` attributions, Grad-CAM spatial attention overlays, paired Wilcoxon/Bootstrap significance testing across `398` non-empty validation frames, Top-15 failure forensics, and **100% exact clean disk-reload verification** (`0.0000` absolute delta across all 6 metrics).

---

## Quantitative Benchmarks (ACDC Full Validation)

### 1. ACDC Night Benchmark & Ablations (`106` Images, `456` GT Objects, Tesla T4)

| Configuration | mAP@50 | mAP@50:95 | Precision | Recall | F1-Score | Latency (ms) | FPS | Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0: Unprocessed -> YOLOv8n` | 0.2060 | 0.0939 | 0.6415 | 0.2237 | 0.3317 | 14.91 | 67.08 | 0.0 |
| `Single Op: Gamma_Mild (0.85)` | 0.2036 | 0.0940 | 0.6211 | 0.2193 | 0.3241 | 15.14 | 66.05 | 1.0 |
| `Single Op: CLAHE_Mild (1.5)` | 0.2133 | 0.1002 | 0.6118 | 0.2281 | 0.3323 | 20.61 | 48.51 | 1.0 |
| **`Fixed Seq: Gamma+CLAHE`** | **0.2239** | **0.1017** | 0.6279 | **0.2368** | **0.3439** | 21.13 | 47.33 | 2.0 |
| `Deep Baseline: Zero-DCE` (ExDark Zero-Shot) | 0.2149 | 0.1000 | **0.6645** | 0.2259 | 0.3372 | 35.25 | 28.37 | 1.0 |
| `M1: Quality-Only RL` | 0.2002 | 0.0931 | 0.6118 | 0.2281 | 0.3323 | 50.26 | 19.90 | 2.0 |
| `M4: Smooth-GT RL (No Cost)` | 0.2122 | 0.0951 | 0.6071 | 0.2237 | 0.3269 | 44.16 | 22.64 | 1.0 |
| **`M5: Proposed PPO (3-Seed Mean ± Std)`** | **0.2129 ± 0.0006** | **0.0985 ± 0.0029** | 0.6102 | 0.2266 | 0.3305 | 44.54 | 22.45 | 1.0 |
| `Transfer: Raw -> RT-DETR-L` | 0.3354 | 0.1700 | 0.6527 | 0.3421 | 0.4489 | 90.33 | 11.07 | 0.0 |
| `Transfer: M5 -> RT-DETR-L` | 0.3264 | 0.1693 | 0.6375 | 0.3355 | 0.4397 | 112.94 | 8.85 | 1.0 |

### 2. Full 406-Image All-Weather Robustness (`M5` Best Seed 123)

| Weather | Images | M0 mAP@50 | Zero-DCE mAP@50 | M5 mAP@50 | Delta vs. M0 | M0 F1 | M5 F1 | M5 FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Night | 106 | 0.2060 | 0.2149 | 0.2133 | `+0.0073` | 0.3317 | 0.3323 | 22.33 |
| Fog | 100 | 0.4065 | 0.4127 | **0.4204** | `+0.0139` | 0.5253 | 0.5287 | 21.61 |
| Rain | 100 | 0.2012 | 0.2025 | **0.2124** | `+0.0112` | 0.3427 | 0.3548 | 22.67 |
| Snow | 100 | 0.3075 | 0.3018 | **0.3329** | `+0.0254` | 0.4481 | 0.4713 | 22.16 |

> **Candid Audit Summary:** While `M5` improves mAP@50 across all four adverse weather conditions and cuts ECE by `21.5%`, our audits transparently document four remaining bottlenecks: (1) deterministic PPO convergence to a 1-step `CLAHE_Mild -> STOP` trajectory, (2) non-significant per-image F1 Wilcoxon deltas (`p = 0.1055`), (3) negative zero-shot transfer to `RT-DETR-L`, and (4) near-zero nighttime two-wheeler recall (`bicycle AP@50 = 0.0099`).

---

## Quickstart (Runs on CPU — No Local GPU Needed)

```bash
git clone [https://github.com/](https://github.com/)<YOUR_USERNAME>/xai-rl-lowlight-detection.git
cd xai-rl-lowlight-detection
pip install -r requirements.txt