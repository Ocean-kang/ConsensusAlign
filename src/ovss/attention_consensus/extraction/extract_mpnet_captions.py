from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from ..common import atomic_torch_save, read_index, sha256_file, write_json


def mean_pool(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract five normalized MPNet caption embeddings per COCO image.")
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--batch-images", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    index = read_index(args.image_index)
    rows, image_ids = index["images"], index["image_ids"]
    if any(len(row.get("captions", [])) != 5 for row in rows):
        raise ValueError("Every image must have exactly five captions")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out.parent / (args.out.stem + ".shards")
    if args.overwrite:
        import shutil
        shutil.rmtree(shard_dir, ignore_errors=True)
        args.out.unlink(missing_ok=True)
        Path(str(args.out) + ".meta.json").unlink(missing_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "image_index_sha256": sha256_file(args.image_index),
        "model_name": args.model_name,
        "max_length": args.max_length,
        "pooling": "attention-mask mean pooling",
        "normalization": "L2 normalize each caption independently; ConsensusAlign loader averages then renormalizes",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    meta_path = Path(str(args.out) + ".meta.json")
    if args.out.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") == config_hash and meta.get("image_ids") == image_ids:
            print(f"Verified complete MPNet cache: {args.out}")
            return

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).eval().to(device)
    shard_paths = []
    for start in tqdm(range(0, len(rows), args.batch_images), desc="MPNet captions"):
        stop = min(start + args.batch_images, len(rows))
        shard = shard_dir / f"{start:09d}_{stop:09d}.pt"
        shard_paths.append(shard)
        if shard.is_file():
            cached = torch.load(shard, map_location="cpu", weights_only=True)
            if cached.get("config_hash") != config_hash or cached.get("start") != start or cached.get("stop") != stop:
                raise ValueError(f"Stale or incompatible caption shard: {shard}")
            continue

        captions = [caption for row in rows[start:stop] for caption in row["captions"]]
        tokens = tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            output = model(**tokens).last_hidden_state
            features = F.normalize(mean_pool(output, tokens["attention_mask"]).float(), dim=-1)
        features = features.reshape(stop - start, 5, -1).half().cpu()
        if features.shape[-1] != 768:
            raise RuntimeError(f"Expected MPNet dimension 768, got {features.shape[-1]}")
        atomic_torch_save(
            {"start": start, "stop": stop, "config_hash": config_hash, "features": features},
            shard,
        )

    pieces = []
    for shard in shard_paths:
        cached = torch.load(shard, map_location="cpu", weights_only=True)
        pieces.append(cached["features"])
    output = torch.cat(pieces, dim=0).contiguous()
    if output.shape != (len(rows), 5, 768):
        raise RuntimeError(f"Unexpected final caption tensor shape: {tuple(output.shape)}")
    atomic_torch_save(output, args.out)
    write_json(
        meta_path,
        {
            **config,
            "config_hash": config_hash,
            "feature_shape": list(output.shape),
            "dtype": str(output.dtype),
            "num_images": len(rows),
            "caption_count_per_image": 5,
            "image_ids": image_ids,
            "caption_ids": [row["caption_ids"] for row in rows],
            "image_index": str(args.image_index.resolve()),
            "row_order": "exact order of image_index",
        },
    )
    import shutil
    shutil.rmtree(shard_dir)
    print(f"Saved MPNet caption embeddings: {args.out}, shape={tuple(output.shape)}")


if __name__ == "__main__":
    main()
