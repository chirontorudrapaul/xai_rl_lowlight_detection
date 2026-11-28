import cv2
import numpy as np
import torch
from stable_baselines3 import PPO
from ultralytics import YOLO

from src.operators import ACTION_NAMES, apply_action, resize_for_detector
from src.state_encoder import (
    LightweightCNNStateEncoder,
    compute_physical_descriptors,
)

DARK_LUM_THRESHOLD = 0.25
PLATT_A = 1.1737
PLATT_B = 0.2364
VALID_COCO_CLASSES = {
    "bicycle",
    "bus",
    "car",
    "motorcycle",
    "person",
    "train",
    "truck",
}


def apply_platt_scaling(
    conf: float, a: float = PLATT_A, b: float = PLATT_B
) -> float:
    p = float(np.clip(conf, 1e-6, 1.0 - 1e-6))
    logit = np.log(p / (1.0 - p))
    return float(1.0 / (1.0 + np.exp(-(a * logit + b))))


class FastMaskedEnhancePipeline:
    def __init__(
        self,
        weights_path: str,
        encoder_model: LightweightCNNStateEncoder,
        max_steps: int = 3,
        allow_stop: bool = True,
        dark_thresh: float = DARK_LUM_THRESHOLD,
    ):
        self.policy = PPO.load(weights_path, device="cpu")
        self.encoder = encoder_model
        self.max_steps = max_steps
        self.allow_stop = allow_stop
        self.dark_thresh = dark_thresh
        self.n_actions = len(ACTION_NAMES)

    @torch.no_grad()
    def process(self, img_rgb: np.ndarray) -> dict:
        current_img, sx, sy = resize_for_detector(img_rgb, max_side=640)
        raw_resized = current_img.copy()
        raw_desc = compute_physical_descriptors(raw_resized)

        used_mask = np.zeros(self.n_actions, dtype=np.float32)
        trajectory = []
        steps = 0

        for step_idx in range(self.max_steps):
            cnn_feat = self.encoder.encode(current_img)
            lum, con, shp, dist, _ = compute_physical_descriptors(current_img)
            budget = (self.max_steps - steps) / float(self.max_steps)
            phys = np.array([lum, con, shp, dist, budget], dtype=np.float32)
            obs = np.concatenate([cnn_feat, phys, used_mask]).astype(np.float32)

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device="cpu").unsqueeze(0)
            dist_obj = self.policy.policy.get_distribution(obs_t)
            logits = dist_obj.distribution.logits.clone()

            for a_i in range(1, self.n_actions):
                if used_mask[a_i] > 0.5:
                    logits[0, a_i] = -1e9
            if (not self.allow_stop) or (step_idx == 0 and lum < self.dark_thresh):
                logits[0, 0] = -1e9

            action_idx = int(torch.argmax(logits, dim=1).item())
            if action_idx == 0:
                trajectory.append("STOP")
                break

            used_mask[action_idx] = 1.0
            current_img = apply_action(current_img, action_idx)
            trajectory.append(ACTION_NAMES[action_idx])
            steps += 1

        enh_desc = compute_physical_descriptors(current_img)
        return {
            "raw_img": raw_resized,
            "enhanced_img": current_img,
            "sx": sx,
            "sy": sy,
            "steps": steps,
            "trajectory": trajectory,
            "raw_stats": {
                "luminance": raw_desc[0],
                "contrast": raw_desc[1],
                "sharpness": raw_desc[2],
                "distortion": raw_desc[3],
                "quality": raw_desc[4],
            },
            "enh_stats": {
                "luminance": enh_desc[0],
                "contrast": enh_desc[1],
                "sharpness": enh_desc[2],
                "distortion": enh_desc[3],
                "quality": enh_desc[4],
            },
        }


def detect_and_annotate(
    img_rgb: np.ndarray,
    detector: YOLO,
    conf_thresh: float = 0.25,
    use_platt: bool = True,
    traffic_only: bool = True,
):
    res = detector(img_rgb, conf=conf_thresh, verbose=False, imgsz=640)[0]
    canvas = img_rgb.copy()
    detections = []

    if len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)

        for box, raw_conf, cid in zip(boxes, confs, cls_ids):
            cls_name = res.names[cid]
            if traffic_only and cls_name not in VALID_COCO_CLASSES:
                continue
            cal_conf = apply_platt_scaling(raw_conf) if use_platt else float(raw_conf)
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 118), 2)
            label = f"{cls_name} {cal_conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), (0, 230, 118), -1
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 2, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )
            detections.append(
                {
                    "Class": cls_name,
                    "Raw Conf": round(float(raw_conf), 4),
                    "Platt Conf": round(float(cal_conf), 4),
                    "Box [x1,y1,x2,y2]": f"[{x1}, {y1}, {x2}, {y2}]",
                }
            )

    return canvas, detections
