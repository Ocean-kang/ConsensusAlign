from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ovss.common import read_json, resolve_classes, resolve_data_path, write_json
from ovss.evaluate import load_split, remap_mask, update_confusion

from .dense_mapping import MultiHeadOVSSPredictor


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate E2/E3 multi-head ConsensusAlign on an existing Talk2DINO-style OVSS config."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text-features", required=True, type=Path)
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--text-name", default="mpnet")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--readout", choices=["dense", "attention", "hybrid"], default="hybrid")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--attention-weight", type=float, default=0.2)
    parser.add_argument("--crop-batch-size", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args(argv)

    config = read_json(args.dataset_config)
    classes = resolve_classes(config, args.dataset_config)
    image_dir = resolve_data_path(args.data_root, config["image_dir"])
    mask_dir = resolve_data_path(args.data_root, config["mask_dir"])
    split_file = resolve_data_path(args.data_root, config.get("split_file"))
    image_ext, mask_ext = config.get("image_ext", ".jpg"), config.get("mask_ext", ".png")
    stems = load_split(split_file, image_dir, image_ext)
    if args.max_images:
        stems = stems[: args.max_images]
    if not stems:
        raise ValueError(f"No images found in {split_file or image_dir}")

    meta_path = Path(str(args.text_features) + ".meta.json")
    if meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get("classes") != classes:
            raise ValueError("Text prototype class order differs from the dataset config")
    predictor = MultiHeadOVSSPredictor(
        args.model,
        args.text_features,
        text_name=args.text_name,
        device=args.device,
        hub_repo=args.hub_repo,
        model_name=args.model_name,
        tau=args.tau,
        readout=args.readout,
    )
    if predictor.num_classes != len(classes):
        raise ValueError("Text prototype count differs from dataset class count")

    ignore = int(config.get("ignore_index", 255))
    confusion = np.zeros((len(classes), len(classes) + 1), dtype=np.int64)
    if args.save_predictions:
        args.save_predictions.mkdir(parents=True, exist_ok=True)

    started = time.time()
    for stem in tqdm(stems, desc=config.get("name", "OVSS")):
        image_path = image_dir / f"{stem}{image_ext}"
        mask_path = mask_dir / f"{stem}{mask_ext}"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(image_path) as image:
            scores = predictor.predict_image(
                image.convert("RGB"),
                attention_weight=args.attention_weight,
                crop_batch_size=args.crop_batch_size,
            )
        with Image.open(mask_path) as mask_image:
            gt_raw = np.asarray(mask_image)
        gt = remap_mask(gt_raw, config, len(classes))
        if gt.shape != tuple(scores.shape[-2:]):
            raise ValueError(
                f"GT size {gt.shape} != prediction size {tuple(scores.shape[-2:])} for {stem}"
            )
        pred = scores.argmax(dim=0).cpu().numpy().astype(np.int64)
        update_confusion(confusion, gt, pred, ignore)
        if args.save_predictions:
            Image.fromarray(pred.astype(np.uint8), mode="L").save(args.save_predictions / f"{stem}.png")

    tp = np.diag(confusion[:, : len(classes)]).astype(np.float64)
    gt_area = confusion.sum(axis=1).astype(np.float64)
    pred_area = confusion[:, : len(classes)].sum(axis=0).astype(np.float64)
    union = gt_area + pred_area - tp
    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    valid_pixels = gt_area.sum()
    pixel_accuracy = float(tp.sum() / valid_pixels * 100.0) if valid_pixels else 0.0
    result = {
        "dataset": config.get("name", args.dataset_config.stem),
        "num_images": len(stems),
        "num_classes": len(classes),
        "mIoU": float(np.nanmean(iou) * 100.0),
        "pixel_accuracy": pixel_accuracy,
        "class_iou": {
            name: (None if np.isnan(value) else float(value * 100.0))
            for name, value in zip(classes, iou)
        },
        "readout": args.readout,
        "tau": args.tau,
        "attention_weight": args.attention_weight,
        "vision_heads": predictor.scorer.head_names,
        "text_encoder": args.text_name,
        "elapsed_seconds": time.time() - started,
        "confusion_matrix_with_oos_column": confusion.tolist(),
        "attention_cleaning": "not enabled in AH-ConsensusAlign v1",
        "PAMR": "not enabled in AH-ConsensusAlign v1",
    }
    write_json(args.out, result)
    print(
        f"mIoU={result['mIoU']:.3f}; pixel_acc={pixel_accuracy:.3f}; "
        f"images={len(stems)}; readout={args.readout}; saved={args.out}"
    )


if __name__ == "__main__":
    main()
