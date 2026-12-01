from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from consensusalign._wp.randomness import Randomness


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def read_index(path: str | Path) -> dict:
    raw = read_json(path)
    rows = raw.get("images") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise ValueError("Image index must contain a non-empty 'images' list")
    ids = [str(row["image_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Image index contains duplicate image_id values")
    for i, row in enumerate(rows):
        if not row.get("file_name"):
            raise ValueError(f"Image index row {i} has no file_name")
        captions = row.get("captions")
        if captions is not None and (not isinstance(captions, list) or len(captions) != 5):
            raise ValueError(f"Image {ids[i]} must contain exactly five captions")
    return {"raw": raw, "images": rows, "image_ids": ids}


def resolve_index_path(manifest_path: str | Path, manifest: dict) -> Path:
    value = manifest.get("row_index")
    if not value:
        raise ValueError("Manifest is missing the required 'row_index' field")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(manifest_path).resolve().parent / path).resolve()


def validate_manifest_identity(manifest_path: str | Path, manifest: dict) -> tuple[list[dict], str]:
    """Verify every feature tensor's sidecar image_ids against the authoritative index."""
    index_path = resolve_index_path(manifest_path, manifest)
    index = read_index(index_path)
    expected_ids = index["image_ids"]
    index_sha = sha256_file(index_path)

    from consensusalign.data import read_tensor

    for modality in ("vision", "text"):
        if not manifest.get(modality):
            raise ValueError(f"Manifest has no {modality} feature views")
        for name, spec in manifest[modality].items():
            feature_path = Path(spec["path"])
            meta_path = Path(str(feature_path) + ".meta.json")
            if not feature_path.is_file():
                raise FileNotFoundError(feature_path)
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Missing feature metadata {meta_path}; refusing to infer row identity from tensor length"
                )
            meta = read_json(meta_path)
            actual_ids = [str(x) for x in meta.get("image_ids", [])]
            if actual_ids != expected_ids:
                raise ValueError(
                    f"Row identity mismatch for {modality}/{name}: metadata image_ids do not exactly "
                    f"match {index_path}. Re-extract using this image index."
                )
            if meta.get("image_index_sha256") not in (None, index_sha):
                raise ValueError(f"Image-index SHA256 mismatch for {modality}/{name}")
            if modality == "text" and meta.get("caption_ids") is not None:
                expected_caption_ids = [
                    [int(x) for x in row.get("caption_ids", [])] for row in index["images"]
                ]
                actual_caption_ids = [
                    [int(x) for x in group] for group in meta["caption_ids"]
                ]
                if actual_caption_ids != expected_caption_ids:
                    raise ValueError(f"Caption ID/order mismatch for {modality}/{name}")
            tensor = read_tensor(feature_path)
            if tensor.shape[0] != len(expected_ids):
                raise ValueError(
                    f"Row count mismatch for {modality}/{name}: {tensor.shape[0]} vs {len(expected_ids)}"
                )
            declared = meta.get("feature_shape")
            if declared is not None and list(tensor.shape) != list(declared):
                raise ValueError(f"Feature shape metadata mismatch for {feature_path}")
    return index["images"], index_sha


def make_unpaired_split(image_ids: list[str], seed: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Mirror consensusalign.data.fitting_data: one permutation, disjoint modality halves."""
    if len(image_ids) < 4:
        raise ValueError("At least four images are required for a useful unpaired split")
    order = Randomness(seed).permutation(len(image_ids))
    vision_rows = order[: len(image_ids) // 2].long()
    text_rows = order[len(image_ids) // 2 :].long()
    vision_ids = {image_ids[i] for i in vision_rows.tolist()}
    text_ids = {image_ids[i] for i in text_rows.tolist()}
    overlap = vision_ids.intersection(text_ids)
    if overlap:
        raise RuntimeError(f"Unpaired split violation: {len(overlap)} overlapping image IDs")
    if len(vision_rows) + len(text_rows) != len(image_ids):
        raise RuntimeError("Unpaired split does not cover the full corpus")
    report = {
        "seed": int(seed),
        "num_pairs": 0,
        "vision_train_images": len(vision_rows),
        "text_train_images": len(text_rows),
        "intersection": 0,
        "vision_image_ids_sha256": hashlib.sha256(
            json.dumps(sorted(vision_ids)).encode("utf-8")
        ).hexdigest(),
        "text_image_ids_sha256": hashlib.sha256(
            json.dumps(sorted(text_ids)).encode("utf-8")
        ).hexdigest(),
        "split_protocol": "Randomness(seed).permutation(N); vision=first floor(N/2), text=remaining rows",
    }
    return vision_rows, text_rows, report
