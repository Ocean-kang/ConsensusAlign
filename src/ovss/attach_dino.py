from __future__ import annotations

import argparse
from pathlib import Path

import torch

from consensusalign import ConsensusAlign
from consensusalign._wp.randomness import Randomness
from consensusalign.data import load_features, read_manifest, read_tensor

from .common import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Attach the 448px DINOv2-Reg encoder while keeping ConsensusAlign PCA and bridge fixed."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--name", default="dinov2_b448_reg")
    parser.add_argument("--source-vision-key", default="dinov2_b")
    parser.add_argument("--text-key", default="mpnet")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--interface-out", type=Path, default=None)
    parser.add_argument(
        "--order-verified",
        action="store_true",
        required=True,
        help="Explicitly confirm that feature row i is the same COCO image as source manifest row i.",
    )
    args = parser.parse_args(argv)

    model = ConsensusAlign.load(args.model)
    manifest = read_manifest(args.train_manifest)
    if args.source_vision_key not in manifest["vision"]:
        raise KeyError(f"'{args.source_vision_key}' is not in train manifest vision keys")
    if args.text_key not in manifest["text"]:
        raise KeyError(f"'{args.text_key}' is not in train manifest text keys")

    source_path = manifest["vision"][args.source_vision_key]["path"]
    source_raw = read_tensor(source_path)
    n = int(source_raw.shape[0])
    if n < 2:
        raise ValueError("Source feature file has fewer than two rows")

    seed = int(model.state["seed"])
    expected_rows = Randomness(seed).permutation(n)[: n // 2]
    stored_rows = model.state.get("rows", {}).get("vision")
    if stored_rows is not None:
        stored_rows = torch.as_tensor(stored_rows, dtype=torch.long)
        if not torch.equal(stored_rows.cpu(), expected_rows.cpu()):
            raise ValueError(
                "Checkpoint row indices do not match the split reconstructed from the supplied manifest/seed. "
                "Use the exact training manifest that created this checkpoint."
            )
        rows = stored_rows
    else:
        rows = expected_rows

    full_features = load_features(args.features)
    if full_features.shape[0] != n:
        raise ValueError(
            f"New DINO features have {full_features.shape[0]} rows, but source COCO features have {n}. "
            "Do not truncate or pad; rebuild the image index in the exact source row order."
        )
    if full_features.shape[1] != 768:
        raise ValueError(f"Expected 768-D DINOv2-B features, got {full_features.shape[1]}")

    print(f"Checkpoint seed={seed}; source rows={n}; attachment fitting rows={len(rows)}")
    print(f"Attaching '{args.name}' to the existing visual latent space. Bridge C remains unchanged.")
    model.attach("vision", args.name, full_features[rows].float())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    interface = model.interface(args.name, args.text_key)
    interface_out = args.interface_out or args.out.with_suffix(".interface.pt")
    interface_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mean_x": interface.mean_x.cpu(),
            "mean_y": interface.mean_y.cpu(),
            "weight": interface.weight.cpu(),
            "vision": args.name,
            "text": args.text_key,
            "seed": seed,
            "source_checkpoint": str(args.model.resolve()),
        },
        interface_out,
    )
    write_json(
        str(args.out) + ".meta.json",
        {
            "attached_vision_encoder": args.name,
            "text_encoder": args.text_key,
            "seed": seed,
            "source_rows": n,
            "fitting_rows": int(len(rows)),
            "bridge_unchanged": True,
            "pca_bases_unchanged": True,
            "checkpoint": str(args.out.resolve()),
            "interface": str(interface_out.resolve()),
        },
    )
    print(f"Saved attached checkpoint: {args.out}")
    print(f"Saved DINOv2-448 / {args.text_key} interface: {interface_out}")


if __name__ == "__main__":
    main()
