
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from ovss.common import read_json, resolve_classes, write_json
from ovss.encode_text import PROMPT_TEMPLATES


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Encode class-name spans with the same contextual MPNet pooling used by G2L phrase training."
    )
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args(argv)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    config = read_json(args.dataset_config)
    classes = resolve_classes(config, args.dataset_config)
    prompts = []
    for class_index, class_name in enumerate(classes):
        for template in PROMPT_TEMPLATES:
            sentence = template.format(class_name)
            start = sentence.find(class_name)
            if start < 0:
                raise RuntimeError(f"Could not locate class span {class_name!r} in prompt {sentence!r}")
            prompts.append((class_index, sentence, start, start + len(class_name)))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("A fast tokenizer is required for phrase-span pooling")
    model = AutoModel.from_pretrained(args.model_name).eval().to(args.device)
    per_class = [[] for _ in classes]

    for offset in tqdm(range(0, len(prompts), args.batch_size), desc="MPNet class spans"):
        batch = prompts[offset : offset + args.batch_size]
        encoded = tokenizer(
            [item[1] for item in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        token_offsets = encoded.pop("offset_mapping")
        model_inputs = {key: value.to(args.device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**model_inputs).last_hidden_state.float()
        for local_index, (class_index, _, char_start, char_end) in enumerate(batch):
            spans = token_offsets[local_index]
            token_mask = (
                (spans[:, 0] < char_end)
                & (spans[:, 1] > char_start)
                & (spans[:, 1] > spans[:, 0])
            )
            if not token_mask.any():
                raise RuntimeError(f"No tokenizer tokens found for class span: {batch[local_index][1]}")
            vector = hidden[local_index, token_mask.to(hidden.device)].mean(dim=0)
            per_class[class_index].append(F.normalize(vector, dim=0).cpu())

    features = torch.stack(
        [F.normalize(torch.stack(values).mean(dim=0), dim=0) for values in per_class],
        dim=0,
    ).float()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, args.out)
    write_json(
        str(args.out) + ".meta.json",
        {
            "model_name": args.model_name,
            "classes": classes,
            "prompt_templates": PROMPT_TEMPLATES,
            "pooling": "contextual MPNet last_hidden_state mean over class-name token span, averaged over prompts",
            "feature_shape": list(features.shape),
            "dimension": int(features.shape[-1]),
        },
    )
    print(f"Saved contextual class phrase features: {args.out}; shape={tuple(features.shape)}")


if __name__ == "__main__":
    main()
