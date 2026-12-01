
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from ovss.common import read_image_index, sha256_file


TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+")
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with",
    "by", "from", "is", "are", "was", "were", "be", "being", "been", "as", "it",
    "this", "that", "these", "those", "he", "she", "they", "we", "his", "her",
    "their", "its", "near", "beside", "behind", "under", "over", "into", "while",
}


def phrase_spans(caption: str, max_per_caption: int = 5):
    """Dependency-free phrase candidates; span embeddings remain contextualized by MPNet."""
    tokens = list(TOKEN_RE.finditer(caption))
    candidates = []
    seen = set()
    for width in (3, 2, 1):
        for start in range(max(0, len(tokens) - width + 1)):
            end = start + width
            words = [tokens[k].group(0).lower() for k in range(start, end)]
            if words[0] in STOPWORDS or words[-1] in STOPWORDS:
                continue
            if not any(word not in STOPWORDS for word in words):
                continue
            char_start, char_end = tokens[start].start(), tokens[end - 1].end()
            phrase = caption[char_start:char_end].strip()
            key = phrase.lower()
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            candidates.append((char_start, char_end, phrase))
    # Longer noun-like spans first, preserving original caption order within a width.
    candidates.sort(key=lambda item: (-(len(TOKEN_RE.findall(item[2]))), item[0]))
    return candidates[:max_per_caption]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build contextual MPNet phrase embeddings from COCO captions, aligned to image-index rows."
    )
    parser.add_argument("--coco-json", required=True, type=Path)
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--max-per-caption", type=int, default=5)
    parser.add_argument("--max-concepts", type=int, default=12)
    args = parser.parse_args(argv)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    rows = read_image_index(args.image_index)
    raw = json.loads(args.coco_json.read_text(encoding="utf-8"))
    captions_by_image = defaultdict(list)
    for annotation in raw.get("annotations", []):
        captions_by_image[str(annotation["image_id"])].append(str(annotation["caption"]))
    records = []
    for row_index, row in enumerate(rows):
        captions = captions_by_image.get(str(row["image_id"]), [])
        if not captions:
            raise ValueError(
                f"No captions for image_id={row['image_id']} at image-index row={row_index}"
            )
        records.extend((row_index, caption) for caption in captions)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("A fast tokenizer is required for contextual phrase-span pooling")
    model = AutoModel.from_pretrained(args.model_name).eval().to(args.device)

    per_image: list[list[tuple[str, torch.Tensor]]] = [[] for _ in rows]
    seen_per_image = [set() for _ in rows]
    for start in tqdm(range(0, len(records), args.batch_size), desc="MPNet phrase cache"):
        batch = records[start : start + args.batch_size]
        texts = [caption for _, caption in batch]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping")
        model_inputs = {key: value.to(args.device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**model_inputs).last_hidden_state.float()

        for local_index, (row_index, caption) in enumerate(batch):
            spans = phrase_spans(caption, args.max_per_caption)
            if not spans:
                spans = [(0, len(caption), caption)]
            row_offsets = offsets[local_index]
            for char_start, char_end, phrase in spans:
                token_mask = (
                    (row_offsets[:, 0] < char_end)
                    & (row_offsets[:, 1] > char_start)
                    & (row_offsets[:, 1] > row_offsets[:, 0])
                )
                if not token_mask.any():
                    continue
                key = phrase.lower()
                if key in seen_per_image[row_index]:
                    continue
                vector = hidden[local_index, token_mask.to(hidden.device)].mean(dim=0)
                vector = F.normalize(vector, dim=0).cpu().half()
                per_image[row_index].append((phrase, vector))
                seen_per_image[row_index].add(key)

    num_images = len(rows)
    max_concepts = int(args.max_concepts)
    dimension = int(model.config.hidden_size)
    concepts = torch.zeros((num_images, max_concepts, dimension), dtype=torch.float16)
    mask = torch.zeros((num_images, max_concepts), dtype=torch.bool)
    phrase_texts = []
    for row_index, values in enumerate(per_image):
        if not values:
            raise ValueError(f"No phrase features extracted for image-index row={row_index}")
        selected = values[:max_concepts]
        phrase_texts.append([phrase for phrase, _ in selected])
        for concept_index, (_, vector) in enumerate(selected):
            concepts[row_index, concept_index] = vector
            mask[row_index, concept_index] = True

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "concepts": concepts,
        "mask": mask,
        "phrases": phrase_texts,
        "metadata": {
            "model_name": args.model_name,
            "pooling": "mean of contextual MPNet last_hidden_state over phrase token spans",
            "phrase_extractor": "dependency-free contiguous 1-3 gram candidates",
            "feature_shape": list(concepts.shape),
            "dimension": dimension,
            "num_images": num_images,
            "image_index": str(args.image_index.resolve()),
            "image_index_sha256": sha256_file(args.image_index),
            "row_order": "exact order of image_index",
        },
    }
    torch.save(payload, args.out)
    print(f"Saved phrase cache: {args.out}")
    print(f"concepts={tuple(concepts.shape)} valid={int(mask.sum())} images={num_images}")


if __name__ == "__main__":
    main()
