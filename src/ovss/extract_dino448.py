from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from consensusalign.data import read_manifest, read_tensor

from .common import read_image_index, resolve_image_path, sha256_file, write_json


class IndexedImages(Dataset):
    def __init__(self, rows, image_root, image_size):
        self.rows = rows
        self.image_root = Path(image_root)
        self.transform = T.Compose(
            [
                T.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = resolve_image_path(row, self.image_root)
        if not path.is_file():
            raise FileNotFoundError(f"Missing COCO image at row {index}: {path}")
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, index


def get_patch_tokens(model, images):
    output = model.forward_features(images)
    if isinstance(output, dict) and "x_norm_patchtokens" in output:
        return output["x_norm_patchtokens"]
    if isinstance(output, dict) and "patch_tokens" in output:
        return output["patch_tokens"]
    raise RuntimeError(
        "Unexpected DINOv2 forward_features output. Expected dict key 'x_norm_patchtokens'."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract DINOv2 ViT-B/14 Reg 448 mean-pooled patch features for ConsensusAlign attachment."
    )
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-manifest", type=Path, default=None)
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit; do not attach a limited file.")
    args = parser.parse_args(argv)

    rows = read_image_index(args.image_index)
    if args.limit:
        rows = rows[: args.limit]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)

    if args.base_manifest and not args.limit:
        manifest = read_manifest(args.base_manifest)
        source_key = "dinov2_b" if "dinov2_b" in manifest["vision"] else next(iter(manifest["vision"]))
        source_n = int(read_tensor(manifest["vision"][source_key]["path"]).shape[0])
        if source_n != len(rows):
            raise ValueError(
                f"Image rows ({len(rows)}) do not match base feature rows ({source_n}) for {source_key}"
            )

    print(f"Loading {args.model_name} from torch.hub repo={args.hub_repo}")
    model = torch.hub.load(args.hub_repo, args.model_name, pretrained=True)
    model.eval().to(device)

    dataset = IndexedImages(rows, args.image_root, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    output = torch.empty((len(rows), 768), dtype=torch.float16)
    for images, indices in tqdm(loader, desc="DINOv2-448"):
        images = images.to(device, non_blocking=True)
        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                patches = get_patch_tokens(model, images)
            if patches.ndim != 3 or patches.shape[-1] != 768:
                raise RuntimeError(f"Expected [B, P, 768] patch tokens, got {tuple(patches.shape)}")
            pooled = patches.float().mean(dim=1)
        output[indices.long()] = pooled.cpu().half()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.out)
    meta = {
        "model_name": args.model_name,
        "hub_repo": args.hub_repo,
        "image_size": args.image_size,
        "feature_type": "mean(x_norm_patchtokens)",
        "feature_shape": list(output.shape),
        "dtype": str(output.dtype),
        "num_images": len(rows),
        "image_index": str(args.image_index.resolve()),
        "image_index_sha256": sha256_file(args.image_index),
        "image_ids": [x["image_id"] for x in rows],
        "row_order": "exact order of image_index",
        "partial_smoke_run": bool(args.limit),
    }
    write_json(str(args.out) + ".meta.json", meta)
    print(f"Saved features: {args.out} shape={tuple(output.shape)}")
    print(f"Saved metadata: {args.out}.meta.json")
    if args.limit:
        print("SMOKE TEST ONLY: this partial feature file cannot be attached to a full ConsensusAlign checkpoint.")


if __name__ == "__main__":
    main()
