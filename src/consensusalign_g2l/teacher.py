
from __future__ import annotations

from pathlib import Path

import torch

from consensusalign import ConsensusAlign


class GlobalTeacher:
    """Frozen global ConsensusAlign interface used only to produce soft relations."""

    def __init__(
        self,
        checkpoint: str | Path,
        vision_name: str,
        text_name: str,
        device: str,
    ):
        self.checkpoint = Path(checkpoint)
        self.model = ConsensusAlign.load(self.checkpoint)
        vision_keys = set(self.model.state["vision"]["factors"])
        text_keys = set(self.model.state["text"]["factors"])
        if vision_name not in vision_keys:
            raise KeyError(
                f"Teacher vision encoder {vision_name!r} is absent from checkpoint. "
                f"Available: {sorted(vision_keys)}"
            )
        if text_name not in text_keys:
            raise KeyError(
                f"Teacher text encoder {text_name!r} is absent from checkpoint. "
                f"Available: {sorted(text_keys)}"
            )
        self.mapping = self.model.interface(vision_name, text_name)
        self.device = torch.device(device)
        self.mapping.mean_x = self.mapping.mean_x.to(self.device).float()
        self.mapping.mean_y = self.mapping.mean_y.to(self.device).float()
        self.mapping.weight = self.mapping.weight.to(self.device).float()
        self.vision_name = vision_name
        self.text_name = text_name

    @torch.inference_mode()
    def similarity(self, image_global: torch.Tensor, text_global: torch.Tensor) -> torch.Tensor:
        return self.mapping.similarity(
            image_global.to(self.device, dtype=torch.float32),
            text_global.to(self.device, dtype=torch.float32),
        )
