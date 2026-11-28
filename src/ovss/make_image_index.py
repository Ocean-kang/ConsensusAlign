from __future__ import annotations

import argparse
import json
from pathlib import Path

from consensusalign.data import read_manifest, read_tensor

from .common import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Create an image-row index from a COCO captions annotation JSON."
    )
    parser.add_argument("--coco-json", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-manifest", type=Path, default=None)
    parser.add_argument(
        "--order",
        choices=["as-stored", "image-id"],
        default="as-stored",
        help="Keep the JSON images array order by default. Use image-id only if that is how the feature rows were created.",
    )
    args = parser.parse_args(argv)

    raw = json.loads(args.coco_json.read_text(encoding="utf-8"))
    images = raw.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("COCO annotation JSON must contain a non-empty 'images' list")
    if args.order == "image-id":
        images = sorted(images, key=lambda x: int(x["id"]))
    rows = [
        {"image_id": int(item["id"]), "file_name": item["file_name"]}
        for item in images
    ]

    if args.base_manifest:
        manifest = read_manifest(args.base_manifest)
        key = "dinov2_b" if "dinov2_b" in manifest["vision"] else next(iter(manifest["vision"]))
        n = int(read_tensor(manifest["vision"][key]["path"]).shape[0])
        if len(rows) != n:
            raise ValueError(
                f"Image-index rows={len(rows)} but source feature rows={n}. "
                "Do not proceed with a mismatched index."
            )
        print(f"Row count matches source feature '{key}': {n}")

    write_json(
        args.out,
        {
            "source_annotation": str(args.coco_json.resolve()),
            "row_order": args.order,
            "num_images": len(rows),
            "images": rows,
        },
    )
    print(f"Saved {len(rows)} image rows to {args.out}")
    print(
        "IMPORTANT: matching row count is not proof of matching row identity. "
        "The image order must be the same order used to create the ConsensusAlign feature tensors."
    )


if __name__ == "__main__":
    main()
