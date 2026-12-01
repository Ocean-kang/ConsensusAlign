
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class DenseStudent(nn.Module):
    """Patch/Head-to-Concept student; DINO and MPNet backbones remain frozen."""

    def __init__(
        self,
        vision_dim: int = 768,
        text_dim: int = 768,
        hidden_dim: int = 512,
        embed_dim: int = 256,
        head_mix: float = 0.5,
        mil_temperature: float = 0.07,
    ):
        super().__init__()
        if not 0.0 <= head_mix <= 1.0:
            raise ValueError("head_mix must be in [0, 1]")
        if mil_temperature <= 0:
            raise ValueError("mil_temperature must be positive")
        self.visual_projector = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.head_mix = float(head_mix)
        self.mil_temperature = float(mil_temperature)

    def project_visual(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.visual_projector(features.float()), dim=-1)

    def project_text(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_projector(features.float()), dim=-1)

    def local_similarity(
        self,
        patches: torch.Tensor,
        attention: torch.Tensor | None,
        concepts: torch.Tensor,
        concept_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return [num_images, num_text_sets] scores using attention-guided local MIL."""
        if patches.ndim != 3 or concepts.ndim != 3:
            raise ValueError("patches and concepts must have shapes [B,P,D] and [B,K,D]")
        if patches.shape[0] == 0 or concepts.shape[0] == 0:
            raise ValueError("Empty image or text batch")
        image_count, patch_count, _ = patches.shape
        text_count, concept_count, _ = concepts.shape

        visual = self.project_visual(patches)
        text = self.project_text(concepts)
        # [I,P,J,K] -> [I,J,P,K]
        patch_concept = torch.matmul(
            visual.reshape(image_count * patch_count, -1),
            text.reshape(text_count * concept_count, -1).T,
        ).reshape(image_count, patch_count, text_count, concept_count).permute(0, 2, 1, 3)

        if attention is None:
            attention = patches.new_full((image_count, 1, patch_count), 1.0 / patch_count)
        else:
            attention = attention.float().clamp_min(1e-8)
            attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        heads = attention.shape[1]
        tau = self.mil_temperature
        log_attention = attention[:, None, :, :, None].clamp_min(1e-8).log()
        patch_evidence = tau * torch.logsumexp(
            patch_concept.unsqueeze(2) / tau + log_attention,
            dim=3,
        )  # [I,J,H,K]

        # Explicit Head Region Features, reusing the last-layer CLS-to-Patch maps.
        region_raw = torch.einsum("ihp,ipd->ihd", attention, patches.float())
        region = self.project_visual(region_raw)
        head_concept = torch.einsum("ihd,jkd->ijhk", region, text)

        combined = self.head_mix * patch_evidence + (1.0 - self.head_mix) * head_concept
        concept_evidence = (
            tau * torch.logsumexp(combined / tau, dim=2) - tau * math.log(max(heads, 1))
        )  # [I,J,K]

        mask = concept_mask.to(device=concept_evidence.device, dtype=concept_evidence.dtype)
        if mask.shape != (text_count, concept_count):
            raise ValueError(
                f"concept_mask must be {(text_count, concept_count)}, got {tuple(mask.shape)}"
            )
        denominator = mask.sum(dim=1).clamp_min(1.0)
        return (concept_evidence * mask.unsqueeze(0)).sum(dim=-1) / denominator.unsqueeze(0)

    def score_patches(
        self,
        patches: torch.Tensor,
        attention: torch.Tensor | None,
        class_text_features: torch.Tensor,
        attention_weight: float = 0.0,
    ) -> torch.Tensor:
        """Return [B,P,C] dense scores for OVSS using the trained projectors."""
        visual = self.project_visual(patches)
        text = self.project_text(class_text_features)
        patch_scores = torch.einsum("bpd,cd->bpc", visual, text)
        if attention_weight <= 0 or attention is None:
            return patch_scores

        attention = attention.float().clamp_min(1e-8)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        region_raw = torch.einsum("bhp,bpd->bhd", attention, patches.float())
        region = self.project_visual(region_raw)
        region_scores = torch.einsum("bhd,cd->bhc", region, text)
        best_heads = region_scores.argmax(dim=1)  # [B,C]
        batch, _, patch_count = attention.shape
        gather_index = best_heads.unsqueeze(-1).expand(batch, -1, patch_count)
        selected_attention = torch.gather(attention, dim=1, index=gather_index).transpose(1, 2)

        patch_z = (patch_scores - patch_scores.mean(dim=1, keepdim=True)) / (
            patch_scores.std(dim=1, keepdim=True, unbiased=False) + 1e-6
        )
        attention_z = (selected_attention - selected_attention.mean(dim=1, keepdim=True)) / (
            selected_attention.std(dim=1, keepdim=True, unbiased=False) + 1e-6
        )
        return patch_z + float(attention_weight) * attention_z
