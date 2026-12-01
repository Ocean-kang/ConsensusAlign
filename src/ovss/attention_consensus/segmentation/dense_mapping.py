from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign
from consensusalign._wp.linalg import center_and_normalize
from ovss.dino_backend import DINOv2Reg
from ovss.inference import OVSSPredictor


class MultiHeadDenseScorer:
    """Multi-native-map dense scoring with class-conditioned head weights."""

    def __init__(self, model: ConsensusAlign, text_name: str, text_features: torch.Tensor, device: str):
        self.device = torch.device(device)
        self.head_names = list(model.state["vision"]["order"])
        if len(self.head_names) < 2:
            raise ValueError("Multi-head OVSS requires an E2/E3 independent-head checkpoint")
        if any("head" not in name for name in self.head_names):
            raise ValueError("The selected model does not contain independent attention-head views")
        try:
            self.head_indices = [int(name.rsplit("head", 1)[1]) for name in self.head_names]
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Cannot recover DINO head indices from {self.head_names}") from exc
        if len(set(self.head_indices)) != len(self.head_indices) or any(i < 0 or i >= 12 for i in self.head_indices):
            raise ValueError(f"Invalid DINO head indices: {self.head_indices}")
        self.interfaces = [model.interface(name, text_name) for name in self.head_names]
        self.mean_x = [item.mean_x.to(self.device).float() for item in self.interfaces]
        self.mean_y = [item.mean_y.to(self.device).float() for item in self.interfaces]
        self.weight = [item.weight.to(self.device).float() for item in self.interfaces]
        self.text_features = text_features.to(self.device).float()
        if self.text_features.ndim != 2 or self.text_features.shape[1] != 768:
            raise ValueError("MPNet class prototypes must have shape [num_classes,768]")
        self.text_centered = [
            center_and_normalize(self.text_features, mean_y) for mean_y in self.mean_y
        ]

    @torch.inference_mode()
    def score(
        self,
        patches: torch.Tensor,
        attention_maps: torch.Tensor,
        *,
        tau: float = 0.1,
        readout: str = "hybrid",
        attention_weight: float = 0.2,
    ) -> torch.Tensor:
        if tau <= 0:
            raise ValueError("tau must be positive")
        if readout not in ("dense", "attention", "hybrid"):
            raise ValueError("readout must be dense, attention or hybrid")
        batch, patch_count, dim = patches.shape
        if attention_maps.shape[0] != batch:
            raise ValueError(f"Attention map batch mismatch: {tuple(attention_maps.shape)}")
        if attention_maps.shape[1] == 12:
            attention_maps = attention_maps[:, self.head_indices, :]
        elif attention_maps.shape[1] != len(self.interfaces):
            raise ValueError(
                f"Attention map shape {tuple(attention_maps.shape)} does not match "
                f"the selected {len(self.interfaces)} heads"
            )
        if attention_maps.shape[2] != patch_count:
            raise ValueError("Attention-map patch count does not match patch tokens")

        patches = patches.float()
        attention_maps = attention_maps.float()
        region_features = torch.einsum("bhp,bpd->bhd", attention_maps, patches)
        # Training stores each attention-pooled head row after L2 normalization.
        region_features = F.normalize(region_features, dim=-1)

        # s[h,c] = cosine(mapped attention-pooled head feature, class text prototype).
        head_region_scores = []
        for h in range(len(self.interfaces)):
            region_x = center_and_normalize(region_features[:, h], self.mean_x[h])
            region_z = F.normalize(region_x @ self.weight[h], dim=-1)
            head_region_scores.append(region_z @ self.text_centered[h].T)
        head_region_scores = torch.stack(head_region_scores, dim=1)
        beta = torch.softmax(head_region_scores / tau, dim=1)

        # B: apply each native head mapping to raw patch tokens, then class-conditionally fuse.
        dense_by_head = []
        flat_patches = patches.reshape(-1, dim)
        for h in range(len(self.interfaces)):
            patch_x = center_and_normalize(flat_patches, self.mean_x[h])
            patch_z = F.normalize(patch_x @ self.weight[h], dim=-1)
            dense = (patch_z @ self.text_centered[h].T).reshape(
                batch, patch_count, self.text_features.shape[0]
            )
            dense_by_head.append(dense)
        dense_by_head = torch.stack(dense_by_head, dim=1)
        dense_scores = (dense_by_head * beta.unsqueeze(2)).sum(dim=1)

        # A: M[p,c] = sum_h beta[h,c] * A[h,p], exactly as specified in the experiment prompt.
        localization = torch.einsum("bhc,bhp->bpc", beta, attention_maps)
        if readout == "attention":
            return localization
        if readout == "dense":
            return dense_scores

        dense_z = (dense_scores - dense_scores.mean(dim=1, keepdim=True)) / (
            dense_scores.std(dim=1, keepdim=True, unbiased=False) + 1e-6
        )
        attention_z = (localization - localization.mean(dim=1, keepdim=True)) / (
            localization.std(dim=1, keepdim=True, unbiased=False) + 1e-6
        )
        return dense_z + float(attention_weight) * attention_z


class MultiHeadOVSSPredictor(OVSSPredictor):
    """Reuse the existing OVSS sliding-window geometry, replacing only its scorer."""

    def __init__(
        self,
        consensus_checkpoint: str | Path,
        text_features_path: str | Path,
        text_name: str = "mpnet",
        device: str = "cuda:0",
        hub_repo: str = "facebookresearch/dinov2",
        model_name: str = "dinov2_vitb14_reg",
        tau: float = 0.1,
        readout: str = "hybrid",
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.consensus = ConsensusAlign.load(consensus_checkpoint)
        text_features = torch.load(text_features_path, map_location="cpu", weights_only=True)
        self.encoder = DINOv2Reg(self.device, hub_repo=hub_repo, model_name=model_name)
        self.scorer = MultiHeadDenseScorer(
            self.consensus, text_name, text_features, str(self.device)
        )
        self.num_classes = int(text_features.shape[0])
        self.tau = float(tau)
        self.readout = readout

    @torch.inference_mode()
    def score_crops(self, crop_batch: torch.Tensor, attention_weight: float):
        patches, attention = self.encoder.encode(crop_batch, need_attention=True)
        scores = self.scorer.score(
            patches,
            attention,
            tau=self.tau,
            readout=self.readout,
            attention_weight=attention_weight,
        )
        grid = int(math.sqrt(scores.shape[1]))
        if grid * grid != scores.shape[1]:
            raise RuntimeError(f"Expected square patch grid, got {scores.shape[1]} tokens")
        scores = scores.transpose(1, 2).reshape(-1, self.num_classes, grid, grid)
        return F.interpolate(scores, size=(448, 448), mode="bilinear", align_corners=False).float()
