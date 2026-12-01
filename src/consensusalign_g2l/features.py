
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from ovss.common import read_image_index, resolve_image_path


class IndexedImageDataset(Dataset):
    """Images and their global Teacher features in the exact image-index row order."""

    def __init__(
        self,
        image_index: str | Path,
        image_root: str | Path,
        global_features: torch.Tensor,
        image_size: int = 448,
    ):
        self.rows = read_image_index(image_index)
        self.image_root = Path(image_root)
        self.global_features = global_features
        if len(self.rows) != len(global_features):
            raise ValueError(
                f"image_index rows={len(self.rows)} != global feature rows={len(global_features)}"
            )
        self.transform = T.Compose(
            [
                T.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = resolve_image_path(row, self.image_root)
        if not path.is_file():
            raise FileNotFoundError(f"Missing image at row {index}: {path}")
        with Image.open(path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, self.global_features[index], index


class ConceptDataset(Dataset):
    """Phrase/Concept cache and global MPNet features in the same COCO row order."""

    def __init__(
        self,
        concepts: torch.Tensor,
        concept_mask: torch.Tensor,
        global_features: torch.Tensor,
    ):
        if concepts.ndim != 3 or concept_mask.shape != concepts.shape[:2]:
            raise ValueError("Expected concepts [N,K,D] and mask [N,K]")
        if global_features.ndim != 2 or global_features.shape[0] != concepts.shape[0]:
            raise ValueError("Global text features must have shape [N,D] and match concept rows")
        self.concepts = concepts
        self.concept_mask = concept_mask
        self.global_features = global_features

    def __len__(self):
        return self.concepts.shape[0]

    def __getitem__(self, index: int):
        return (
            self.concepts[index],
            self.concept_mask[index],
            self.global_features[index],
            index,
        )


def load_concept_cache(path: str | Path):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or not {"concepts", "mask"}.issubset(cache):
        raise ValueError("Concept cache must contain 'concepts' and 'mask' tensors")
    concepts = cache["concepts"]
    mask = cache["mask"].bool()
    if concepts.ndim != 3 or mask.shape != concepts.shape[:2]:
        raise ValueError("Invalid concept cache tensor shapes")
    return concepts, mask, cache.get("metadata", {})
