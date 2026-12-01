#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

: "${COCO_CAPTIONS_JSON:?Set COCO_CAPTIONS_JSON to captions_train2014.json or captions_val2014.json}"
: "${COCO_IMAGE_ROOT:?Set COCO_IMAGE_ROOT to train2014/ or val2014/}"
: "${OUT_DIR:?Set OUT_DIR, e.g. data/ovss/attention_consensus/train}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
WORKERS="${WORKERS:-8}"
SPLIT="${SPLIT:-train}"

mkdir -p "$OUT_DIR"
EXTRA=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA+=(--overwrite); fi
INDEX="$OUT_DIR/${SPLIT}_index.json"
FEATURES="$OUT_DIR/features"
mkdir -p "$FEATURES"

python -m ovss.attention_consensus.extraction.build_coco_index \
  --coco-json "$COCO_CAPTIONS_JSON" \
  --out "$INDEX"

python -m ovss.attention_consensus.extraction.extract_dino_attention \
  --image-index "$INDEX" \
  --image-root "$COCO_IMAGE_ROOT" \
  --out-dir "$FEATURES" \
  --batch-size "$BATCH_SIZE" \
  --workers "$WORKERS" \
  --device "$DEVICE" \
  "${EXTRA[@]}"

python -m ovss.attention_consensus.extraction.extract_mpnet_captions \
  --image-index "$INDEX" \
  --out "$FEATURES/mpnet_captions.pt" \
  --device "$DEVICE" \
  "${EXTRA[@]}"

echo "Extraction complete: $OUT_DIR"
