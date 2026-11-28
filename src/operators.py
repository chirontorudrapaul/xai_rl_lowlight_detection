import cv2
import numpy as np


class EnhancementOperators:
    @staticmethod
    def clahe_mild(img_rgb: np.ndarray, clip_limit: float = 1.5) -> np.ndarray:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
        return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    @staticmethod
    def clahe_strong(img_rgb: np.ndarray, clip_limit: float = 3.5) -> np.ndarray:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
        return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    @staticmethod
    def gamma_mild(img_rgb: np.ndarray, gamma: float = 0.85) -> np.ndarray:
        table = np.array(
            [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
        )
        return cv2.LUT(img_rgb, table)

    @staticmethod
    def denoise_light(img_rgb: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(img_rgb, d=3, sigmaColor=15, sigmaSpace=15)

    @staticmethod
    def contrast_soft(
        img_rgb: np.ndarray, alpha: float = 1.08, beta: int = 6
    ) -> np.ndarray:
        return cv2.convertScaleAbs(img_rgb, alpha=alpha, beta=beta)

    @staticmethod
    def color_balance_soft(img_rgb: np.ndarray, blend: float = 0.50) -> np.ndarray:
        img_f = img_rgb.astype(np.float32) + 1e-5
        avg_r = np.mean(img_f[:, :, 0])
        avg_g = np.mean(img_f[:, :, 1])
        avg_b = np.mean(img_f[:, :, 2])
        avg_gray = (avg_r + avg_g + avg_b) / 3.0
        bal = img_f.copy()
        bal[:, :, 0] *= np.clip(avg_gray / avg_r, 0.80, 1.25)
        bal[:, :, 1] *= np.clip(avg_gray / avg_g, 0.80, 1.25)
        bal[:, :, 2] *= np.clip(avg_gray / avg_b, 0.80, 1.25)
        out = (1.0 - blend) * img_f + blend * bal
        return np.clip(out, 0, 255).astype(np.uint8)


ACTION_NAMES = [
    "STOP",
    "CLAHE_Mild",
    "CLAHE_Strong",
    "Gamma_Mild",
    "Denoise_Light",
    "Contrast_Soft",
    "ColorBalance_Soft",
]

ACTION_COSTS = {0: 0.0, 1: 0.10, 2: 0.14, 3: 0.05, 4: 0.12, 5: 0.05, 6: 0.07}


def apply_action(img_rgb: np.ndarray, action_idx: int) -> np.ndarray:
    if action_idx == 1:
        return EnhancementOperators.clahe_mild(img_rgb)
    if action_idx == 2:
        return EnhancementOperators.clahe_strong(img_rgb)
    if action_idx == 3:
        return EnhancementOperators.gamma_mild(img_rgb)
    if action_idx == 4:
        return EnhancementOperators.denoise_light(img_rgb)
    if action_idx == 5:
        return EnhancementOperators.contrast_soft(img_rgb)
    if action_idx == 6:
        return EnhancementOperators.color_balance_soft(img_rgb)
    return img_rgb


def resize_for_detector(img_rgb: np.ndarray, max_side: int = 640):
    h, w = img_rgb.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, new_w / float(w), new_h / float(h)
    return img_rgb.copy(), 1.0, 1.0
