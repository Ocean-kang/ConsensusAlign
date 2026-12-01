from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ..common import read_index, read_json, sha256_file, write_json


def feature_meta(path: Path, image_ids: list[str], index_sha: str):
    meta_path = Path(str(path) + ".meta.json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Feature tensor or metadata missing: {path}")
    meta = read_json(meta_path)
    if [str(x) for x in meta.get("image_ids", [])] != image_ids:
        raise ValueError(f"Feature row identity mismatch: {path}")
    if meta.get("image_index_sha256") not in (None, index_sha):
        raise ValueError(f"Feature index hash mismatch: {path}")
    return meta


def save_mean_head_feature(features_dir: Path, image_ids: list[str], index_sha: str) -> Path:
    out = features_dir / "mean_heads.pt"
    meta_path = Path(str(out) + ".meta.json")
    if out.is_file() and meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get("image_ids") == image_ids and meta.get("image_index_sha256") == index_sha:
            return out

    accumulator = None
    for head in range(12):
        path = features_dir / f"head{head:02d}.pt"
        feature_meta(path, image_ids, index_sha)
        tensor = torch.load(path, map_location="cpu", weights_only=True).float()
        accumulator = tensor if accumulator is None else accumulator + tensor
    mean = F.normalize(accumulator / 12.0, dim=-1).half().contiguous()
    torch.save(mean, out)
    write_json(
        meta_path,
        {
            "feature_type": "L2-normalized arithmetic mean of 12 L2-normalized attention-head features",
            "feature_shape": list(mean.shape),
            "dtype": str(mean.dtype),
            "num_images": len(image_ids),
            "image_ids": image_ids,
            "image_index_sha256": index_sha,
            "view": "mean_attention_heads",
        },
    )
    return out


def relative(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), base.resolve())


def build_one(name: str, vision_paths: dict[str, Path], text_path: Path, index_path: Path, out_dir: Path):
    index = read_index(index_path)
    image_ids = index["image_ids"]
    index_sha = sha256_file(index_path)
    for path in list(vision_paths.values()) + [text_path]:
        feature_meta(path, image_ids, index_sha)

    manifest = {
        "layout": "paired-corpus",
        "task": "alignment",
        "experiment": name,
        "row_index": relative(index_path, out_dir),
        "image_index_sha256": index_sha,
        "vision": {key: {"path": relative(path, out_dir)} for key, path in vision_paths.items()},
        "text": {"mpnet": {"path": relative(text_path, out_dir)}},
        "protocol": {
            "num_pairs": 0,
            "unpaired_split": "delegated unchanged to consensusalign.data.fitting_data",
            "text_reduction": "normalize each of five caption vectors; mean over captions; normalize again",
        },
    }
    path = out_dir / f"{name}.json"
    write_json(path, manifest)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create E0/E1/E2 manifests from indexed COCO features.")
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--features-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--include-e3", action="store_true", help="Also create 3/6/9/12-head sensitivity manifests.")
    args = parser.parse_args(argv)

    index = read_index(args.image_index)
    image_ids = index["image_ids"]
    index_sha = sha256_file(args.image_index)
    features_dir = args.features_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    global_path = features_dir / "global_mean_patch.pt"
    cls_path = features_dir / "global_cls.pt"
    text_path = features_dir / "mpnet_captions.pt"
    # Accept a shared feature directory or a text tensor copied/symlinked into it.
    if not text_path.is_file():
        raise FileNotFoundError(
            f"Expected {text_path}. Put/symlink mpnet_captions.pt and its .meta.json beside DINO features."
        )
    for head in range(12):
        feature_meta(features_dir / f"head{head:02d}.pt", image_ids, index_sha)
    feature_meta(global_path, image_ids, index_sha)
    feature_meta(cls_path, image_ids, index_sha)
    feature_meta(text_path, image_ids, index_sha)

    mean_path = save_mean_head_feature(features_dir, image_ids, index_sha)
    outputs = []
    outputs.append(
        build_one(
            "e0_global_mean_patch",
            {"dinov2_b_mean_patch448": global_path},
            text_path,
            args.image_index,
            out_dir,
        )
    )
    outputs.append(
        build_one(
            "e0_global_cls",
            {"dinov2_b_cls448": cls_path},
            text_path,
            args.image_index,
            out_dir,
        )
    )
    outputs.append(
        build_one(
            "e1_mean_head",
            {"dinov2_b_mean_head448": mean_path},
            text_path,
            args.image_index,
            out_dir,
        )
    )
    all_heads = {f"dinov2_b_head{i:02d}": features_dir / f"head{i:02d}.pt" for i in range(12)}
    outputs.append(build_one("e2_independent_heads", all_heads, text_path, args.image_index, out_dir))

    if args.include_e3:
        for count in (3, 6, 9, 12):
            if count == 12:
                selected = list(range(12))
            else:
                selected = sorted({round(i * 11 / (count - 1)) for i in range(count)})
            views = {
                f"dinov2_b_head{i:02d}": features_dir / f"head{i:02d}.pt"
                for i in selected
            }
            outputs.append(
                build_one(f"e3_heads_{count}", views, text_path, args.image_index, out_dir)
            )
            print(f"E3 {count} heads: {selected}")

    print("Created manifests:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
