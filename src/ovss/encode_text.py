from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from .common import read_class_names, read_json, resolve_classes, write_json


PROMPT_TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a black and white photo of a {}.",
    "a low contrast photo of a {}.",
    "a high contrast photo of a {}.",
    "a bad photo of a {}.",
    "a good photo of a {}.",
    "a photo of a small {}.",
    "a photo of a big {}.",
    "a photo of the {}.",
    "a blurry photo of the {}.",
    "a black and white photo of the {}.",
    "a low contrast photo of the {}.",
    "a high contrast photo of the {}.",
    "a bad photo of the {}.",
    "a good photo of the {}.",
    "a photo of the small {}.",
    "a photo of the big {}.",
]


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Encode class text prototypes with the all-mpnet-base-v2 encoder used by ConsensusAlign."
    )
    parser.add_argument("--classes-file", type=Path, default=None)
    parser.add_argument("--dataset-config", type=Path, default=None,
                        help="Optional Talk2DINO-style dataset config; classes can be read from mmseg.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args(argv)

    if bool(args.classes_file) == bool(args.dataset_config):
        raise ValueError("Provide exactly one of --classes-file or --dataset-config")
    if args.dataset_config:
        dataset_config = read_json(args.dataset_config)
        classes = resolve_classes(dataset_config, args.dataset_config)
    else:
        classes = read_class_names(args.classes_file)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).eval().to(device)
    texts = [template.format(name) for name in classes for template in PROMPT_TEMPLATES]

    sentence_features = []
    for start in tqdm(range(0, len(texts), args.batch_size), desc="MPNet prompts"):
        batch_text = texts[start : start + args.batch_size]
        tokens = tokenizer(
            batch_text,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            output = model(**tokens).last_hidden_state
            embeddings = mean_pool(output, tokens["attention_mask"])
            embeddings = F.normalize(embeddings.float(), dim=-1)
        sentence_features.append(embeddings.cpu())

    all_features = torch.cat(sentence_features, dim=0)
    features = all_features.reshape(len(classes), len(PROMPT_TEMPLATES), -1).mean(dim=1)
    features = F.normalize(features, dim=-1).float()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, args.out)
    write_json(
        str(args.out) + ".meta.json",
        {
            "model_name": args.model_name,
            "pooling": "attention-mask mean pooling",
            "prompt_templates": PROMPT_TEMPLATES,
            "classes": classes,
            "feature_shape": list(features.shape),
            "dimension": int(features.shape[-1]),
        },
    )
    print(f"Saved {len(classes)} text prototypes to {args.out}; shape={tuple(features.shape)}")


if __name__ == "__main__":
    main()
