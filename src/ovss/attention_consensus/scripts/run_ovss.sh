#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${MODEL:?Set MODEL to an E2/E3 model.pt checkpoint}"
: "${TEXT_FEATURES:?Set TEXT_FEATURES to MPNet class prototype tensor}"
: "${DATASET_CONFIG:?Set DATASET_CONFIG, e.g. src/ovss/configs/voc20.json}"
: "${OUT:?Set OUT}"
DATA_ROOT="${DATA_ROOT:-data}"
DEVICE="${DEVICE:-cuda:0}"
READOUT="${READOUT:-hybrid}"
ATTENTION_WEIGHT="${ATTENTION_WEIGHT:-0.2}"
TAU="${TAU:-0.1}"

python -m ovss.attention_consensus.segmentation.evaluate_ovss \
  --model "$MODEL" \
  --text-features "$TEXT_FEATURES" \
  --dataset-config "$DATASET_CONFIG" \
  --data-root "$DATA_ROOT" \
  --device "$DEVICE" \
  --readout "$READOUT" \
  --attention-weight "$ATTENTION_WEIGHT" \
  --tau "$TAU" \
  --out "$OUT"
