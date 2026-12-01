from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign
from consensusalign.data import load_features, read_manifest, read_tensor
from consensusalign.evaluation import alignment_metrics, retrieval_metrics

from ..common import validate_manifest_identity, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate paired validation data only; report FOSCTTM, mean rank and bidirectional R@K."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest.resolve())
    rows, index_sha = validate_manifest_identity(args.manifest, manifest)
    model = ConsensusAlign.load(args.model)
    images = {name: load_features(spec) for name, spec in manifest["vision"].items()}
    results = []

    for text_name, spec in manifest["text"].items():
        raw = read_tensor(spec["path"])
        if raw.ndim == 3:
            if raw.shape[1] != 5:
                raise ValueError("Validation retrieval tensor must contain five captions per image")
            captions = F.normalize(raw.float(), dim=-1)
            flat = captions.reshape(-1, captions.shape[-1])
            owners = torch.arange(len(raw)).repeat_interleave(raw.shape[1])
            valid = torch.isfinite(flat).all(dim=1)
            flat, owners = flat[valid], owners[valid]
            reduced = load_features(spec)
        elif raw.ndim == 2:
            flat = F.normalize(raw.float(), dim=-1)
            owners = torch.arange(len(raw))
            reduced = load_features(spec)
        else:
            raise ValueError(f"Unsupported validation text shape: {tuple(raw.shape)}")

        for vision_name, image_features in images.items():
            interface = model.interface(vision_name, text_name)
            aligned = alignment_metrics(
                interface,
                image_features,
                reduced,
                seed=int(model.state["seed"]),
                block_size=args.block_size,
            )
            retrieval = retrieval_metrics(
                interface,
                image_features,
                flat,
                owners,
                block_size=args.block_size,
            )
            results.append(
                {
                    "vision": vision_name,
                    "text": text_name,
                    **aligned,
                    **retrieval,
                }
            )

    output = {
        "task": "paired_validation_alignment_and_retrieval",
        "validation_only": True,
        "training_used_pairs": 0,
        "model": str(args.model.resolve()),
        "seed": int(model.state["seed"]),
        "num_validation_images": len(rows),
        "image_index_sha256": index_sha,
        "results": results,
    }
    write_json(args.out, output)
    for row in results:
        print(
            f"{row['vision']} -> {row['text']}: FOSCTTM={row['foscttm']:.5f}, "
            f"MeanRank={row['mean_rank']:.1f}, I2T R@1={row['i2t_R@1']:.4f}, "
            f"T2I R@1={row['t2i_R@1']:.4f}"
        )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
