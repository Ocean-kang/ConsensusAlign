from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from ..common import sha256_file, write_json


def build_index(annotation_path: Path, expected_captions: int = 5) -> dict:
    import json

    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = raw.get("images")
    annotations = raw.get("annotations")
    if not isinstance(images, list) or not images:
        raise ValueError("COCO captions JSON must contain a non-empty images list")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("COCO captions JSON must contain a non-empty annotations list")

    image_by_id = {}
    for row in images:
        image_id = int(row["id"])
        if image_id in image_by_id:
            raise ValueError(f"Duplicate COCO image ID: {image_id}")
        image_by_id[image_id] = str(row["file_name"])

    captions_by_image = defaultdict(list)
    annotation_ids = set()
    for ann in annotations:
        image_id = int(ann["image_id"])
        ann_id = int(ann["id"])
        if ann_id in annotation_ids:
            raise ValueError(f"Duplicate COCO annotation ID: {ann_id}")
        annotation_ids.add(ann_id)
        if image_id not in image_by_id:
            raise ValueError(f"Caption annotation {ann_id} references unknown image {image_id}")
        caption = str(ann.get("caption", "")).strip()
        if not caption:
            raise ValueError(f"Empty caption in annotation {ann_id}")
        captions_by_image[image_id].append((ann_id, caption))

    # Require at least five captions.
    # Extra captions are deterministically truncated by annotation ID.
    caption_counts = {
        image_id: len(captions_by_image.get(image_id, []))
        for image_id in image_by_id
    }

    insufficient = {
        image_id: count
        for image_id, count in caption_counts.items()
        if count < expected_captions
    }

    if insufficient:
        preview = list(insufficient.items())[:20]
        raise ValueError(
            f"Found {len(insufficient)} images with fewer than "
            f"{expected_captions} captions. Examples: {preview}"
        )

    rows = []
    dropped_caption_audit = []

    for image_id in sorted(image_by_id):
        # Stable ordering: ascending COCO annotation ID.
        pairs = sorted(
            captions_by_image[image_id],
            key=lambda x: x[0]
        )

        kept_pairs = pairs[:expected_captions]
        dropped_pairs = pairs[expected_captions:]

        if dropped_pairs:
            dropped_caption_audit.append({
                "image_id": image_id,
                "original_caption_count": len(pairs),
                "kept_caption_ids": [x[0] for x in kept_pairs],
                "dropped_caption_ids": [x[0] for x in dropped_pairs],
                "dropped_captions": [x[1] for x in dropped_pairs],
            })

        rows.append({
            "image_id": image_id,
            "file_name": image_by_id[image_id],
            "caption_ids": [x[0] for x in kept_pairs],
            "captions": [x[1] for x in kept_pairs],
        })

    return {
        "source_annotation": str(annotation_path.resolve()),
        "annotation_sha256": sha256_file(annotation_path),
        "row_order": "ascending COCO image_id",
        "expected_captions_per_image": expected_captions,
        "caption_selection_policy": (
            "Sort by annotation ID ascending; retain first five; "
            "drop extras; fail if fewer than five."
        ),
        "num_images": len(rows),
        "num_source_caption_annotations": len(annotations),
        "num_captions": sum(len(x["captions"]) for x in rows),
        "num_images_with_extra_captions": len(dropped_caption_audit),
        "num_extra_captions_dropped": sum(
            len(x["dropped_caption_ids"])
            for x in dropped_caption_audit
        ),
        "dropped_caption_audit": dropped_caption_audit,
        "images": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a strict, deterministic COCO image/caption row index.")
    parser.add_argument("--coco-json", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-captions", type=int, default=5)
    args = parser.parse_args(argv)
    if args.expected_captions != 5:
        raise ValueError("AH-ConsensusAlign v1 requires exactly five original captions per image")
    result = build_index(args.coco_json, args.expected_captions)
    write_json(args.out, result)
    print(
        f"Saved {result['num_images']} images / {result['num_captions']} captions "
        f"to {args.out}; order=ascending image_id"
    )


if __name__ == "__main__":
    main()
