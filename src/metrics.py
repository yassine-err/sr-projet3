"""Métriques : PSNR / SSIM (canal Y, bords retirés = facteur, comme dans la littérature SR) et LPIPS."""
from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import structural_similarity


def to_y(img: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> luminance Y (ITU-R BT.601, plage 16-235) en float64."""
    img = img.astype(np.float64)
    return 16.0 + (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    return t.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


def psnr_y(sr: np.ndarray, hr: np.ndarray, border: int = 4) -> float:
    a, b = to_y(sr), to_y(hr)
    if border:
        a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_y(sr: np.ndarray, hr: np.ndarray, border: int = 4) -> float:
    a, b = to_y(sr), to_y(hr)
    if border:
        a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    return float(structural_similarity(a, b, data_range=255.0, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


class LPIPSMetric:
    """LPIPS officiel (paquet `lpips`, réseau AlexNet). Renvoie None si les poids ne sont pas accessibles."""

    def __init__(self, device="cpu"):
        self.fn = None
        try:
            import lpips
            self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            self.device = device
        except Exception as e:  # pas d'accès à download.pytorch.org, etc.
            self.error = repr(e)

    @property
    def available(self):
        return self.fn is not None

    @torch.no_grad()
    def __call__(self, sr: torch.Tensor, hr: torch.Tensor):
        if self.fn is None:
            return None
        return float(self.fn(sr[None].to(self.device) * 2 - 1, hr[None].to(self.device) * 2 - 1).item())
