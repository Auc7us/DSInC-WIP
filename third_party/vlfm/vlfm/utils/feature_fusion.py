import math
import torch
import torch.nn.functional as F
import numpy as np
import cv2

def per_query_gated_fusion(
    Qb: torch.Tensor, Qn: torch.Tensor, *, mode: str = "legacy",
    mu: float = None, beta_g: float = None,
) -> torch.Tensor:
    if mode == "cosine":
        if mu is None or beta_g is None or not math.isfinite(mu) or not math.isfinite(beta_g) or beta_g <= 0:
            raise ValueError("Cosine fusion requires finite mu and positive beta_g calibrated on embeddings")
        if Qb.shape != Qn.shape or Qb.ndim != 2:
            raise ValueError("Fusion operands must have the same (K, D) shape")
        dtype = torch.promote_types(torch.promote_types(Qb.dtype, Qn.dtype), torch.float32)
        base, incoming = Qb.to(dtype), Qn.to(dtype)
        unit_base = F.normalize(base, dim=-1, eps=1e-8)
        unit_new = F.normalize(incoming, dim=-1, eps=1e-8)
        cosine = (unit_base * unit_new).sum(dim=-1, keepdim=True).clamp(-1, 1)
        weight = torch.sigmoid((mu - cosine) / beta_g)
        return base + weight * unit_new
    if mode == "convex":
        if mu is None or beta_g is None or not math.isfinite(mu) or not math.isfinite(beta_g) or beta_g <= 0:
            raise ValueError("Convex fusion requires finite mu and positive beta_g calibrated on embeddings")
        if Qb.shape != Qn.shape or Qb.ndim != 2:
            raise ValueError("Fusion operands must have the same (K, D) shape")
        dtype = torch.promote_types(torch.promote_types(Qb.dtype, Qn.dtype), torch.float32)
        unit_base = F.normalize(Qb.to(dtype), dim=-1, eps=1e-8)
        unit_new = F.normalize(Qn.to(dtype), dim=-1, eps=1e-8)
        cosine = (unit_base * unit_new).sum(dim=-1, keepdim=True).clamp(-1, 1)
        gate = torch.sigmoid((cosine - mu) / beta_g)
        return F.normalize(gate * unit_base + (1.0 - gate) * unit_new, dim=-1, eps=1e-8)
    if mode != "legacy":
        raise ValueError(f"Unknown fusion mode: {mode}")
    K, D = Qb.shape

    scores = (Qb * Qn).sum(dim=1) / math.sqrt(D)

    gates = torch.sigmoid(scores).unsqueeze(1)

    novelty = (1 - gates) * Qn

    fused = Qb + novelty
    return fused


class FusionWindow:

    def __init__(self, size=8, patience=5, threshold=0.85, mode="legacy", mu=None, beta_g=None):
        if size < 1 or patience < 1:
            raise ValueError("Window size and redundancy patience must be positive")
        if mode not in ("legacy", "cosine", "convex", "mean", "latest"):
            raise ValueError(f"Unknown fusion mode: {mode}")
        if mode in ("cosine", "convex") and (
            mu is None or beta_g is None or not math.isfinite(mu)
            or not math.isfinite(beta_g) or beta_g <= 0
        ):
            raise ValueError("Cosine fusion requires finite mu and positive beta_g")
        self.size, self.patience, self.threshold = size, patience, threshold
        self.mode, self.mu, self.beta_g = mode, mu, beta_g
        self.fused = None
        self._outgoing_fused = None
        self._outgoing_count = 0
        self._latest_feat = None
        self.count = 0
        self.redundant_frames = 0

    def _append(self, accumulator, feat):
        if self.mode == "latest":
            return feat
        if self.mode == "mean":
            return feat if accumulator is None else accumulator + feat
        if accumulator is None:
            if self.mode in ("cosine", "convex"):
                dtype = torch.promote_types(feat.dtype, torch.float32)
                return F.normalize(feat.to(dtype), dim=-1, eps=1e-8)
            return feat
        return per_query_gated_fusion(
            accumulator, feat, mode=self.mode, mu=self.mu, beta_g=self.beta_g,
        )

    def accumulate(self, feat):
        self.fused = self._append(self.fused, feat)
        self._latest_feat = feat
        self.count += 1

    def finish_step(self, similarity, has_peers=True, sharing_enabled=True):
        redundant = has_peers and similarity >= self.threshold
        if self.mode == "latest":
            if sharing_enabled and self._latest_feat is not None:
                self._outgoing_fused = self._latest_feat
                self._outgoing_count = 1
            self._latest_feat = None
            if self.count < self.size:
                return None
            outgoing = self._outgoing_fused if sharing_enabled else None
            self.fused = None
            self._outgoing_fused = None
            self._outgoing_count = 0
            self.count = 0
            return outgoing
        if redundant:
            self.redundant_frames += 1
        else:
            self.redundant_frames = 0
            if sharing_enabled and self._latest_feat is not None:
                self._outgoing_fused = self._append(self._outgoing_fused, self._latest_feat)
                self._outgoing_count += 1
        self._latest_feat = None
        if self.count < self.size:
            return None
        outgoing = self._outgoing_fused if sharing_enabled and not redundant else None
        if outgoing is not None and self.mode == "mean":
            outgoing = outgoing / max(self._outgoing_count, 1)
        self.fused = None
        self._outgoing_fused = None
        self._outgoing_count = 0
        self.count = 0
        return outgoing

def compute_cosine_similarity(feat1: torch.Tensor, feat2: torch.Tensor) -> float:
    a = F.normalize(feat1.float(), dim=-1, eps=1e-8)
    b = F.normalize(feat2.float(), dim=-1, eps=1e-8)
    return float((a * b).sum(dim=-1).mean())


def overlay_robot_maps(vm1: np.ndarray, vm2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    bgr1 = cv2.cvtColor(vm1, cv2.COLOR_RGB2BGR)
    bgr2 = cv2.cvtColor(vm2, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(bgr1, alpha, bgr2, 1.0 - alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
