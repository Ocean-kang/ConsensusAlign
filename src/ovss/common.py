from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image_index(path: str | Path) -> list[dict]:
    raw = read_json(path)
    rows = raw["images"] if isinstance(raw, dict) and "images" in raw else raw
    if not isinstance(rows, list) or not rows:
        raise ValueError("Image index must be a non-empty list or an object containing 'images'")
    result = []
    for i, item in enumerate(rows):
        if isinstance(item, str):
            result.append({"image_id": str(i), "file_name": item})
            continue
        if not isinstance(item, dict):
            raise ValueError(f"Invalid image-index row {i}: expected a string or object")
        file_name = item.get("file_name") or item.get("path") or item.get("image_path")
        if not file_name:
            raise ValueError(f"Image-index row {i} has no file_name/path/image_path")
        image_id = item.get("image_id", item.get("id", i))
        result.append({"image_id": str(image_id), "file_name": str(file_name)})
    return result


def resolve_image_path(row: dict, image_root: str | Path) -> Path:
    path = Path(row["file_name"]).expanduser()
    if path.is_absolute():
        return path
    return Path(image_root).expanduser() / path


def read_class_names(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = read_json(path)
        if isinstance(raw, dict):
            raw = raw.get("classes", raw.get("class_names"))
        if not isinstance(raw, list):
            raise ValueError("Class JSON must be a list or contain 'classes'")
        names = [str(x).strip() for x in raw]
    else:
        names = [x.strip() for x in path.read_text(encoding="utf-8").splitlines()]
        names = [x for x in names if x and not x.startswith("#")]
    if not names or any(not x for x in names):
        raise ValueError(f"No valid class names found in {path}")
    if len(set(names)) != len(names):
        raise ValueError("Class names must be unique and ordered")
    return names


def resolve_classes(config: dict, config_path: str | Path) -> list[str]:
    if config.get("classes"):
        names = [str(x).strip() for x in config["classes"]]
    elif config.get("classes_file"):
        p = Path(config_path).parent / config["classes_file"]
        names = read_class_names(p)
    elif config.get("classes_from_mmseg"):
        try:
            import mmseg.datasets as mmseg_datasets
            dataset_cls = getattr(mmseg_datasets, config["classes_from_mmseg"])
            names = list(dataset_cls.CLASSES)
        except Exception as exc:
            raise RuntimeError(
                f"Could not resolve {config['classes_from_mmseg']} from mmseg. "
                "Install the Talk2DINO/mmseg environment or provide classes_file in the dataset config."
            ) from exc
    else:
        raise ValueError("Dataset config must provide classes, classes_file or classes_from_mmseg")
    if not names or len(set(names)) != len(names):
        raise ValueError("Dataset class list must be non-empty and unique")
    return names


def resolve_data_path(data_root: str | Path, value: str | None) -> Path | None:
    if value is None:
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(data_root).expanduser() / p


def tensor_rows(path: str | Path) -> int:
    try:
        x = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        x = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(x, torch.Tensor) or x.ndim < 2:
        raise ValueError(f"Expected a tensor file with at least 2 dimensions: {path}")
    return int(x.shape[0])
