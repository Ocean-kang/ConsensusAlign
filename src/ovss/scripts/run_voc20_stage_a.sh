#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

MODEL="${MODEL:-outputs/coco/seed_00/anchors_0000/model.pt}"
DEVICE="${DEVICE:-cuda:2}"
DATA_ROOT="${DATA_ROOT:-data}"
OUT="${OUT:-outputs/ovss}"

python -m ovss.check_env \
  --train-manifest configs/coco_train.json \
  --model "$MODEL" \
  --data-root "$DATA_ROOT"

echo "This script assumes the following files already exist:"
echo "  $DATA_ROOT/ovss/coco_train2014_image_index.json"
echo "  $DATA_ROOT/ovss/dinov2_b448_reg_mean.pt"
echo "Run make_image_index.py and extract_dino448.py first if they do not exist."

python -m ovss.attach_dino \
  --model "$MODEL" \
  --train-manifest configs/coco_train.json \
  --features "$DATA_ROOT/ovss/dinov2_b448_reg_mean.pt" \
  --name dinov2_b448_reg \
  --source-vision-key dinov2_b \
  --text-key mpnet \
  --out "$OUT/consensusalign_dino448_mpnet.pt" \
  --interface-out "$OUT/dinov2_b448_mpnet.interface.pt" \
  --order-verified

python -m ovss.encode_text \
  --classes-file src/ovss/configs/voc20.json \
  --out "$OUT/text/voc20_mpnet.pt" \
  --device "$DEVICE"

python -m ovss.evaluate \
  --model "$OUT/consensusalign_dino448_mpnet.pt" \
  --text-features "$OUT/text/voc20_mpnet.pt" \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root "$DATA_ROOT" \
  --device "$DEVICE" \
  --attention-weight 0.0 \
  --out "$OUT/eval/voc20_dense.json"

python -m ovss.evaluate \
  --model "$OUT/consensusalign_dino448_mpnet.pt" \
  --text-features "$OUT/text/voc20_mpnet.pt" \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root "$DATA_ROOT" \
  --device "$DEVICE" \
  --attention-weight 0.2 \
  --out "$OUT/eval/voc20_dense_attention.json"
