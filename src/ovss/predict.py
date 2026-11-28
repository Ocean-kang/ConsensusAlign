from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import read_class_names, read_json
from .encode_text import main as encode_text_main
from .inference import OVSSPredictor


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run dense open-vocabulary segmentation on one image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text-features", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision-name", default="dinov2_b448_reg")
    parser.add_argument("--text-name", default="mpnet")
    parser.add_argument("--attention-weight", type=float, default=0.0)
    parser.add_argument("--background-threshold", type=float, default=None)
    parser.add_argument("--crop-batch-size", type=int, default=4)
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    args = parser.parse_args(argv)

    meta = read_json(str(args.text_features) + ".meta.json")
    classes = meta["classes"]
    predictor = OVSSPredictor(
        args.model,
        args.text_features,
        vision_name=args.vision_name,
        text_name=args.text_name,
        device=args.device,
        hub_repo=args.hub_repo,
        model_name=args.model_name,
    )
    with Image.open(args.image) as image:
        image = image.convert("RGB")
        scores = predictor.predict_image(
            image,
            attention_weight=args.attention_weight,
            crop_batch_size=args.crop_batch_size,
        )
    max_score, pred = scores.max(dim=0)
    pred = pred.numpy().astype(np.uint8)
    if args.background_threshold is not None:
        pred[max_score.numpy() < args.background_threshold] = 255
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred, mode="L").save(args.out)
    print(f"Saved indexed segmentation mask: {args.out}")
    print("Class order:")
    for i, name in enumerate(classes):
        print(f"  {i}: {name}")


if __name__ == "__main__":
    main()
