from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .common import read_json, resolve_classes, resolve_data_path, write_json
from .inference import OVSSPredictor


def load_split(split_path: Path | None, image_dir: Path, image_ext: str):
    if split_path is None:
        return sorted(p.stem for p in image_dir.glob(f"*{image_ext}"))
    values = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        value = line.strip().split()[0] if line.strip() else ""
        if value:
            values.append(Path(value).stem)
    return values


def remap_mask(mask: np.ndarray, config: dict, num_classes: int) -> np.ndarray:
    ignore = int(config.get("ignore_index", 255))
    if mask.ndim == 3:
        raise ValueError(
            "Ground-truth mask is RGB. This evaluator expects indexed PNG masks; "
            "convert the palette/RGB masks to class IDs first."
        )
    raw = mask.astype(np.int64)
    if config.get("label_map"):
        mapped = np.full(raw.shape, ignore, dtype=np.int64)
        for source, target in config["label_map"].items():
            mapped[raw == int(source)] = int(target)
    else:
        offset = int(config.get("mask_label_offset", 0))
        mapped = raw - offset
        if offset:
            mapped[raw == 0] = ignore
    mapped[raw == ignore] = ignore
    mapped[(mapped < 0) | (mapped >= num_classes)] = ignore
    return mapped


def update_confusion(confusion: np.ndarray, gt: np.ndarray, pred: np.ndarray, ignore: int):
    classes = confusion.shape[0]
    valid = (gt != ignore) & (gt >= 0) & (gt < classes)
    gt = gt[valid].astype(np.int64)
    pred = pred[valid].astype(np.int64)
    pred[(pred < 0) | (pred >= classes)] = classes
    bins = np.bincount(gt * (classes + 1) + pred, minlength=classes * (classes + 1))
    confusion += bins.reshape(classes, classes + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate ConsensusAlign dense OVSS on a Talk2DINO-style benchmark split.")
    parser.add_argument("--model", required=True, type=Path, help="Attached ConsensusAlign checkpoint")
    parser.add_argument("--text-features", required=True, type=Path, help="MPNet class prototype tensor")
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vision-name", default="dinov2_b448_reg")
    parser.add_argument("--text-name", default="mpnet")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--attention-weight", type=float, default=0.0)
    parser.add_argument("--background-threshold", type=float, default=None)
    parser.add_argument("--crop-batch-size", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args(argv)

    config = read_json(args.dataset_config)
    classes = resolve_classes(config, args.dataset_config)
    if len(classes) < 2:
        raise ValueError("OVSS benchmark must contain at least two classes")
    image_dir = resolve_data_path(args.data_root, config["image_dir"])
    mask_dir = resolve_data_path(args.data_root, config["mask_dir"])
    split_file = resolve_data_path(args.data_root, config.get("split_file"))
    image_ext = config.get("image_ext", ".jpg")
    mask_ext = config.get("mask_ext", ".png")
    stems = load_split(split_file, image_dir, image_ext)
    if args.max_images:
        stems = stems[: args.max_images]
    if not stems:
        raise ValueError(f"No images found in split: {split_file or image_dir}")

    meta_path = Path(str(args.text_features) + ".meta.json")
    if meta_path.is_file():
        text_meta = read_json(meta_path)
        if text_meta.get("classes") != classes:
            raise ValueError(
                "Text prototype class order does not match dataset config. "
                "Re-run encode_text.py using this benchmark's class list."
            )

    predictor = OVSSPredictor(
        args.model,
        args.text_features,
        vision_name=args.vision_name,
        text_name=args.text_name,
        device=args.device,
        hub_repo=args.hub_repo,
        model_name=args.model_name,
    )
    if predictor.num_classes != len(classes):
        raise ValueError(f"Text prototypes={predictor.num_classes}, dataset classes={len(classes)}")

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
            image = image.convert("RGB")
            score_map = predictor.predict_image(
                image,
                attention_weight=args.attention_weight,
                crop_batch_size=args.crop_batch_size,
            )
        with Image.open(mask_path) as mask_image:
            gt_raw = np.asarray(mask_image)
        gt = remap_mask(gt_raw, config, len(classes))
        if gt.shape != tuple(score_map.shape[-2:]):
            raise ValueError(
                f"GT size {gt.shape} != prediction size {tuple(score_map.shape[-2:])} for {stem}"
            )
        max_score, pred = score_map.max(dim=0)
        pred = pred.numpy().astype(np.int64)
        if args.background_threshold is not None:
            pred[max_score.numpy() < args.background_threshold] = len(classes)
        update_confusion(confusion, gt, pred, ignore)

        if args.save_predictions:
            saved = pred.copy()
            saved[saved >= len(classes)] = 255
            Image.fromarray(saved.astype(np.uint8), mode="L").save(args.save_predictions / f"{stem}.png")

    tp = np.diag(confusion[:, : len(classes)]).astype(np.float64)
    gt_area = confusion.sum(axis=1).astype(np.float64)
    pred_area = confusion[:, : len(classes)].sum(axis=0).astype(np.float64)
    union = gt_area + pred_area - tp
    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    result = {
        "dataset": config.get("name", args.dataset_config.stem),
        "num_images": len(stems),
        "num_classes": len(classes),
        "mIoU": float(np.nanmean(iou) * 100.0),
        "class_iou": {
            name: (None if np.isnan(value) else float(value * 100.0))
            for name, value in zip(classes, iou)
        },
        "attention_weight": args.attention_weight,
        "background_threshold": args.background_threshold,
        "vision_encoder": args.vision_name,
        "text_encoder": args.text_name,
        "elapsed_seconds": time.time() - started,
        "confusion_matrix_with_oos_column": confusion.tolist(),
    }
    write_json(args.out, result)
    print(f"mIoU={result['mIoU']:.3f}; images={len(stems)}; saved={args.out}")


if __name__ == "__main__":
    main()
