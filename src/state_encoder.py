from typing import Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class LightweightCNNStateEncoder(nn.Module):
    def __init__(self, device: Optional[torch.device] = None):
        super().__init__()
        self.device = device or torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        try:
            backbone = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT
            )
        except Exception:
            backbone = models.mobilenet_v3_small(weights=None)
        self.features = backbone.features.to(self.device).eval()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        for param in self.parameters():
            param.requires_grad = False
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1
        )
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1
        )

    @torch.no_grad()
    def encode(self, img_rgb: np.ndarray) -> np.ndarray:
        thumb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        t = (
            torch.from_numpy(thumb)
            .to(self.device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        t = (t - self.mean) / self.std
        feat = self.pool(self.features(t)).flatten()
        blocks = feat.view(8, -1).mean(dim=1)
        return torch.sigmoid(blocks).cpu().numpy().astype(np.float32)


def compute_physical_descriptors(img_rgb: np.ndarray):
    small = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    lum = float(np.mean(gray) / 255.0)
    contrast = min(float(np.std(gray) / 128.0), 1.0)
    sharpness = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0, 1.0)
    sat_high = float(np.mean(gray >= 250))
    sat_low = float(np.mean(gray <= 5))
    distortion = min(sat_high + 0.25 * sat_low, 1.0)
    exposure = max(0.0, 1.0 - abs(lum - 0.42) * 2.0)
    q_score = float(0.45 * exposure + 0.35 * contrast + 0.20 * sharpness)
    return lum, contrast, sharpness, distortion, q_score


def compute_policy_gradcam(
    img_rgb: np.ndarray, encoder_mod: LightweightCNNStateEncoder
) -> np.ndarray:
    activations, gradients = [], []
    target_layer = encoder_mod.features[-1]
    h1 = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
    h2 = target_layer.register_full_backward_hook(
        lambda m, gi, go: gradients.append(go[0])
    )

    thumb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    t = (
        torch.from_numpy(thumb)
        .to(encoder_mod.device, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        / 255.0
    )
    t = (t - encoder_mod.mean) / encoder_mod.std
    t.requires_grad_(True)

    with torch.enable_grad():
        for p in encoder_mod.parameters():
            p.requires_grad_(True)
        score = encoder_mod.pool(encoder_mod.features(t)).flatten().norm(p=2)
        encoder_mod.zero_grad()
        score.backward()
        for p in encoder_mod.parameters():
            p.requires_grad_(False)

    h1.remove()
    h2.remove()

    act = activations[0].detach()[0]
    grad = gradients[0].detach()[0]
    cam = F.relu((grad.mean(dim=(1, 2), keepdim=True) * act).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / max(1e-6, float(cam.max() - cam.min()))
    cam_resized = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    )
    return cv2.addWeighted(img_rgb, 0.55, heatmap, 0.45, 0)
