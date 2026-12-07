"""Zero-DCE (Guo et al., CVPR 2020) - reference-free curve estimation.

Architecture matches the official implementation so the official pretrained
weights (nightvision/weights/zero_dce.pth) load directly.
"""
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover - optional dependency guard
    torch = None
    nn = None

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "zero_dce.pth"


if nn is not None:
    class DCENet(nn.Module):
        def __init__(self, nf: int = 32):
            super().__init__()
            self.relu = nn.ReLU(inplace=True)
            c = lambda i, o: nn.Conv2d(i, o, 3, 1, 1, bias=True)
            self.e_conv1, self.e_conv2 = c(3, nf), c(nf, nf)
            self.e_conv3, self.e_conv4 = c(nf, nf), c(nf, nf)
            self.e_conv5, self.e_conv6 = c(nf * 2, nf), c(nf * 2, nf)
            self.e_conv7 = c(nf * 2, 24)

        def forward(self, x):
            x1 = self.relu(self.e_conv1(x))
            x2 = self.relu(self.e_conv2(x1))
            x3 = self.relu(self.e_conv3(x2))
            x4 = self.relu(self.e_conv4(x3))
            x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
            x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
            curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
            return torch.split(curves, 3, dim=1)  # 8 curve-parameter maps


class ZeroDCE:
    def __init__(self, weights: Path = WEIGHTS, device: str = None, max_side: int = 1600):
        if torch is None or nn is None:
            raise ModuleNotFoundError(
                "Zero-DCE requires PyTorch. Install dependencies with `pip install -r requirements.txt`."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = DCENet().to(self.device).eval()
        self.net.load_state_dict(torch.load(weights, map_location=self.device))
        self.max_side = max_side

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray, strength: float = 1.0, iters: int = 8,
                 preserve_color: float = 0.8) -> np.ndarray:
        """Enhance a uint8 BGR image. strength in (0,1] blends curve iterations."""
        import cv2
        h, w = bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        src = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1 else bgr
        rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device)
        rs = self.net(x)
        out = x
        for r in rs[:iters]:
            out = out + r * (out * out - out)
        if preserve_color > 0:
            lum = lambda t: 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
            gain = (lum(out) + 1e-3) / (lum(x) + 1e-3)
            ratio = (x * gain).clamp(0, 1)
            out = preserve_color * ratio + (1 - preserve_color) * out
        out = x + strength * (out - x)
        out = out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        out = cv2.cvtColor((out * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        if scale < 1:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return out
