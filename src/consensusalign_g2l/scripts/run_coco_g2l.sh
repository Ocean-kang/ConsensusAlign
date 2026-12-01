#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

# Override these variables for your server layout.
MODEL="${MODEL:-outputs/ovss/consensusalign_dino448_mpnet.pt}"
DEVICE="${DEVICE:-cuda:2}"
DATA_ROOT="${DATA_ROOT:-data}"
COCO_JSON="${COCO_JSON:-$DATA_ROOT/coco2014/annotations/captions_train2014.json}"
IMAGE_ROOT="${IMAGE_ROOT:-$DATA_ROOT/coco2014/train2014}"
IMAGE_INDEX="${IMAGE_INDEX:-$DATA_ROOT/ovss/coco_train2014_image_index.json}"
CONCEPT_CACHE="${CONCEPT_CACHE:-$DATA_ROOT/ovss/coco_train2014_mpnet_concepts.pt}"
GLOBAL_IMAGE="${GLOBAL_IMAGE:-$DATA_ROOT/ovss/dinov2_b448_reg_mean.pt}"
OUT="${OUT:-outputs/g2l/seed123}"

# 1) Reuse the image index already used by the ConsensusAlign OVSS pipeline.
if [[ ! -f "$IMAGE_INDEX" ]]; then
  python -m ovss.make_image_index \
    --coco-json "$COCO_JSON" \
    --base-manifest configs/coco_train.json \
    --order as-stored \
    --out "$IMAGE_INDEX"
fi

# 2) Build contextual MPNet phrase features. This is a one-time preprocessing step.
if [[ ! -f "$CONCEPT_CACHE" ]]; then
  python -m consensusalign_g2l.prepare_text \
    --coco-json "$COCO_JSON" \
    --image-index "$IMAGE_INDEX" \
    --out "$CONCEPT_CACHE" \
    --device "$DEVICE" \
    --batch-size 128 \
    --max-concepts 12
fi

# 3) Train Global-Teacher -> Dense-Student.
python -m consensusalign_g2l.train \
  --teacher-model "$MODEL" \
  --train-manifest configs/coco_train.json \
  --teacher-vision-key dinov2_b448_reg \
  --teacher-text-key mpnet \
  --teacher-image-features "$GLOBAL_IMAGE" \
  --image-index "$IMAGE_INDEX" \
  --image-root "$IMAGE_ROOT" \
  --text-concepts "$CONCEPT_CACHE" \
  --out "$OUT" \
  --device "$DEVICE" \
  --epochs 10 \
  --steps-per-epoch 500 \
  --batch-size 8 \
  --workers 8 \
  --lambda-klot 1.0 \
  --lambda-local 0.5

echo "G2L training finished: $OUT/best.pt"
