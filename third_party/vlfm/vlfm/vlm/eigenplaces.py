"""EigenPlaces global place descriptor (gmberton/eigenplaces, ResNet50, 512-d).

Used as an alternative to BLIP-2 image features for inter-agent frame matching:
one L2-normalised (1, 512) descriptor per RGB frame.
"""
from typing import Optional

import numpy as np
import torch

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_MODELS = {}


def _load(device: torch.device, backbone: str, dim: int) -> torch.nn.Module:
    key = (str(device), backbone, dim)
    if key not in _MODELS:
        model = torch.hub.load(
            "gmberton/eigenplaces", "get_trained_model",
            backbone=backbone, fc_output_dim=dim, trust_repo=True,
        )
        _MODELS[key] = model.eval().to(device)
    return _MODELS[key]


class EigenPlacesEncoder:
    """Shared (per process) EigenPlaces model; call with an HxWx3 uint8 RGB frame."""

    def __init__(self, device: Optional[torch.device] = None, backbone: str = "ResNet50", dim: int = 512):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = _load(self.device, backbone, dim)
        self._mean = _IMAGENET_MEAN.to(self.device)
        self._std = _IMAGENET_STD.to(self.device)

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.ascontiguousarray(rgb[..., :3]), device=self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = (x - self._mean) / self._std
        desc = self.model(x)  # (1, D), L2-normalised by the model
        return desc.float().clone()
