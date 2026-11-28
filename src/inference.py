import argparse
import os
import time
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

from src.pipeline import FastMaskedEnhancePipeline, detect_and_annotate
from src.state_encoder import LightweightCNNStateEncoder, compute_policy_gradcam


def main():
    parser = argparse.ArgumentParser(
        description="XAI-RL v5 Single-Image Inference (CPU/GPU)"
    )
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--weights",
        default="checkpoints/ppo_M5_seed123.zip",
        help="Path to trained PPO checkpoint",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection threshold")
    parser.add_argument(
        "--output", default="xai_rl_output.png", help="Saved comparison figure path"
    )
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    encoder = LightweightCNNStateEncoder()
    allow_stop = "M1" not in os.path.basename(args.weights)
    max_steps = 2 if not allow_stop else 3
    pipe = FastMaskedEnhancePipeline(
        args.weights, encoder, max_steps=max_steps, allow_stop=allow_stop
    )
    detector = YOLO("yolov8n.pt")

    t0 = time.time()
    out = pipe.process(rgb)
    raw_vis, raw_dets = detect_and_annotate(
        out["raw_img"], detector, conf_thresh=args.conf, use_platt=False
    )
    enh_vis, enh_dets = detect_and_annotate(
        out["enhanced_img"], detector, conf_thresh=args.conf, use_platt=True
    )
    elapsed_ms = (time.time() - t0) * 1000.0
    cam_enh = compute_policy_gradcam(out["enhanced_img"], encoder)

    traj = " -> ".join(out["trajectory"])
    print(f"Trajectory        : {traj} ({out['steps']} active step(s))")
    print(f"Raw Detections    : {len(raw_dets)} | M5 Detections: {len(enh_dets)}")
    print(f"End-to-End Latency: {elapsed_ms:.1f} ms")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(raw_vis)
    axes[0].set_title(f"Raw YOLOv8n ({len(raw_dets)} objs)")
    axes[1].imshow(enh_vis)
    axes[1].set_title(f"M5 Enhanced + Platt ({traj} | {len(enh_dets)} objs)")
    axes[2].imshow(cam_enh)
    axes[2].set_title("MobileNetV3-Small Grad-CAM")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.output, dpi=180)
    print(f"Saved visual comparison to: {args.output}")


if __name__ == "__main__":
    main()
