
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from ovss.common import read_json, resolve_classes, resolve_data_path, write_json
from ovss.dino_backend import DINOv2Reg
from ovss.evaluate import load_split, remap_mask, update_confusion

from .models import DenseStudent


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class StudentPredictor:
    def __init__(
        self,
        checkpoint: str | Path,
        text_features_path: str | Path,
        device: str,
        hub_repo: str,
        model_name: str,
    ):
        self.device = torch.device(device)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported G2L student checkpoint format")
        self.student = DenseStudent(**payload["model_config"]).to(self.device)
        self.student.load_state_dict(payload["model_state"])
        self.student.eval()
        text_features = torch.load(text_features_path, map_location="cpu", weights_only=True)
        if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2:
            raise ValueError("Text prototypes must be a [num_classes,768] tensor")
        if text_features.shape[1] != payload["model_config"]["text_dim"]:
            raise ValueError(
                f"Text dimension {text_features.shape[1]} != Student text dimension "
                f"{payload['model_config']['text_dim']}"
            )
        self.text_features = text_features.to(self.device).float()
        self.encoder = DINOv2Reg(self.device, hub_repo=hub_repo, model_name=model_name)
        self.num_classes = int(text_features.shape[0])

    @torch.inference_mode()
    def score_crops(self, crop_batch: torch.Tensor, attention_weight: float):
        patches, attention = self.encoder.encode(
            crop_batch,
            need_attention=attention_weight > 0,
        )
        scores = self.student.score_patches(
            patches,
            attention,
            self.text_features,
            attention_weight=attention_weight,
        )
        grid = int(math.sqrt(scores.shape[1]))
        if grid * grid != scores.shape[1]:
            raise RuntimeError(f"Expected square patch grid, got {scores.shape[1]} tokens")
        scores = scores.transpose(1, 2).reshape(-1, self.num_classes, grid, grid)
        return F.interpolate(scores, size=(448, 448), mode="bilinear", align_corners=False).float()

    @torch.inference_mode()
    def predict_image(
        self,
        image: Image.Image,
        attention_weight: float = 0.2,
        crop_size: int = 448,
        stride: int = 224,
        max_width: int = 2048,
        crop_batch_size: int = 4,
    ) -> torch.Tensor:
        image = image.convert("RGB")
        original_w, original_h = image.size
        scale = min(max_width / max(original_w, 1), crop_size / max(original_h, 1))
        resized_w = max(1, int(round(original_w * scale)))
        resized_h = max(1, int(round(original_h * scale)))
        image = image.resize((resized_w, resized_h), resample=Image.Resampling.BICUBIC)

        tensor = TF.to_tensor(image)
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        padded_h = max(crop_size, resized_h)
        padded_w = max(crop_size, resized_w)
        tensor = F.pad(tensor, (0, padded_w - resized_w, 0, padded_h - resized_h))

        def positions(length):
            if length <= crop_size:
                return [0]
            values = list(range(0, length - crop_size + 1, stride))
            last = length - crop_size
            if values[-1] != last:
                values.append(last)
            return values

        coords = [(y, x) for y in positions(padded_h) for x in positions(padded_w)]
        crops = [
            tensor[:, y : y + crop_size, x : x + crop_size]
            for y, x in coords
        ]
        score_sum = torch.zeros(
            (self.num_classes, padded_h, padded_w), dtype=torch.float32, device="cpu"
        )
        count = torch.zeros((1, padded_h, padded_w), dtype=torch.float32, device="cpu")
        for start in range(0, len(crops), crop_batch_size):
            batch = torch.stack(crops[start : start + crop_batch_size]).to(self.device)
            batch_scores = self.score_crops(batch, attention_weight).cpu()
            for j, score in enumerate(batch_scores):
                y, x = coords[start + j]
                score_sum[:, y : y + crop_size, x : x + crop_size] += score
                count[:, y : y + crop_size, x : x + crop_size] += 1
        score_map = score_sum / count.clamp_min(1.0)
        score_map = score_map[:, :resized_h, :resized_w]
        return F.interpolate(
            score_map.unsqueeze(0),
            size=(original_h, original_w),
            mode="bilinear",
            align_corners=False,
        )[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a G2L dense Student on a Talk2DINO-style OVSS split.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text-features", required=True, type=Path)
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--attention-weight", type=float, default=0.2)
    parser.add_argument("--background-threshold", type=float, default=None)
    parser.add_argument("--crop-batch-size", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args(argv)

    config = read_json(args.dataset_config)
    classes = resolve_classes(config, args.dataset_config)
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
            raise ValueError("Text prototype class order does not match the dataset config")

    predictor = StudentPredictor(
        args.model,
        args.text_features,
        args.device,
        args.hub_repo,
        args.model_name,
    )
    if predictor.num_classes != len(classes):
        raise ValueError(f"Text prototypes={predictor.num_classes}, dataset classes={len(classes)}")

    ignore = int(config.get("ignore_index", 255))
    confusion = np.zeros((len(classes), len(classes) + 1), dtype=np.int64)
    if args.save_predictions:
        args.save_predictions.mkdir(parents=True, exist_ok=True)

    started = time.time()
    for stem in tqdm(stems, desc=config.get("name", "G2L OVSS")):
        image_path = image_dir / f"{stem}{image_ext}"
        mask_path = mask_dir / f"{stem}{mask_ext}"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(image_path) as image:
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
        "student_checkpoint": str(args.model.resolve()),
        "elapsed_seconds": time.time() - started,
        "confusion_matrix_with_oos_column": confusion.tolist(),
    }
    write_json(args.out, result)
    print(f"mIoU={result['mIoU']:.3f}; images={len(stems)}; saved={args.out}")


if __name__ == "__main__":
    main()
