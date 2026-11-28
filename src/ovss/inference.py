from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from consensusalign import ConsensusAlign

from .dino_backend import DINOv2Reg, DenseConsensusScorer


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class OVSSPredictor:
    def __init__(
        self,
        consensus_checkpoint: str | Path,
        text_features_path: str | Path,
        vision_name: str = "dinov2_b448_reg",
        text_name: str = "mpnet",
        device: str = "cuda:0",
        hub_repo: str = "facebookresearch/dinov2",
        model_name: str = "dinov2_vitb14_reg",
    ):
        self.device = torch.device(device)
        self.consensus = ConsensusAlign.load(consensus_checkpoint)
        text_features = torch.load(text_features_path, map_location="cpu", weights_only=True)
        if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2:
            raise ValueError("Text prototype file must contain a [num_classes,768] tensor")
        if text_features.shape[1] != 768:
            raise ValueError(f"MPNet prototypes must be 768-D, got {text_features.shape[1]}")
        self.encoder = DINOv2Reg(self.device, hub_repo=hub_repo, model_name=model_name)
        self.scorer = DenseConsensusScorer(
            self.consensus, vision_name, text_name, text_features, str(self.device)
        )
        self.num_classes = int(text_features.shape[0])

    @torch.inference_mode()
    def score_crops(self, crop_batch: torch.Tensor, attention_weight: float):
        need_attention = attention_weight > 0
        patches, attention = self.encoder.encode(crop_batch, need_attention=need_attention)
        scores = self.scorer.score(patches, attention, attention_weight)
        grid = int(math.sqrt(scores.shape[1]))
        if grid * grid != scores.shape[1]:
            raise RuntimeError(f"Expected square patch grid, got {scores.shape[1]} tokens")
        scores = scores.transpose(1, 2).reshape(-1, self.num_classes, grid, grid)
        scores = F.interpolate(scores, size=(448, 448), mode="bilinear", align_corners=False)
        return scores.float()

    @torch.inference_mode()
    def predict_image(
        self,
        image: Image.Image,
        attention_weight: float = 0.0,
        crop_size: int = 448,
        stride: int = 224,
        max_width: int = 2048,
        crop_batch_size: int = 4,
    ) -> torch.Tensor:
        image = image.convert("RGB")
        original_w, original_h = image.size

        # Match Talk2DINO's (max width=2048, height=448) keep-ratio test scale.
        scale = min(max_width / max(original_w, 1), crop_size / max(original_h, 1))
        resized_w = max(1, int(round(original_w * scale)))
        resized_h = max(1, int(round(original_h * scale)))
        image = image.resize((resized_w, resized_h), resample=Image.Resampling.BICUBIC)

        tensor = TF.to_tensor(image)
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        padded_h = max(crop_size, resized_h)
        padded_w = max(crop_size, resized_w)
        tensor = F.pad(tensor, (0, padded_w - resized_w, 0, padded_h - resized_h))

        def positions(length):
            if length <= crop_size:
                return [0]
            values = list(range(0, length - crop_size + 1, stride))
            last = length - crop_size
            if values[-1] != last:
                values.append(last)
            return values

        coords = [(y, x) for y in positions(padded_h) for x in positions(padded_w)]
        crops = [
            tensor[:, y : y + crop_size, x : x + crop_size]
            for y, x in coords
        ]

        score_sum = torch.zeros(
            (self.num_classes, padded_h, padded_w), dtype=torch.float32, device="cpu"
        )
        count = torch.zeros((1, padded_h, padded_w), dtype=torch.float32, device="cpu")

        for start in range(0, len(crops), crop_batch_size):
            batch_crops = torch.stack(crops[start : start + crop_batch_size])
            batch_scores = self.score_crops(batch_crops.to(self.device), attention_weight).cpu()
            for j, score in enumerate(batch_scores):
                y, x = coords[start + j]
                score_sum[:, y : y + crop_size, x : x + crop_size] += score
                count[:, y : y + crop_size, x : x + crop_size] += 1

        score_map = score_sum / count.clamp_min(1.0)
        score_map = score_map[:, :resized_h, :resized_w]
        score_map = F.interpolate(
            score_map.unsqueeze(0),
            size=(original_h, original_w),
            mode="bilinear",
            align_corners=False,
        )[0]
        return score_map
