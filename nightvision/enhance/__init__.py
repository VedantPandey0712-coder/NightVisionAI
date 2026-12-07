try:
    from .zero_dce import ZeroDCE
except ModuleNotFoundError:  # pragma: no cover - optional dependency guard
    class ZeroDCE:
        def __init__(self, *args, **kwargs):
            raise ModuleNotFoundError(
                "Zero-DCE requires PyTorch. Install dependencies with `pip install -r requirements.txt`."
            )

from .classical import retinex_enhance, gamma_clahe_enhance, denoise, lift_to_target

__all__ = ["ZeroDCE", "retinex_enhance", "gamma_clahe_enhance", "denoise", "lift_to_target"]
