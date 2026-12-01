#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${VAL_MANIFEST_DIR:?Set VAL_MANIFEST_DIR containing E0/E1/E2 validation manifests}"
: "${MODEL_ROOT:?Set MODEL_ROOT to the matching training output root}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
SEED_INDICES="${SEED_INDICES:-0}"

for EXP in e0_global_mean_patch e1_mean_head e2_independent_heads; do
  for SEED_INDEX in $SEED_INDICES; do
    MODEL="$MODEL_ROOT/$EXP/seed_${SEED_INDEX}/model.pt"
    OUT="$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/alignment.json"
    python -m ovss.attention_consensus.training.evaluate_alignment \
      --model "$MODEL" \
      --manifest "$VAL_MANIFEST_DIR/$EXP.json" \
      --out "$OUT"
  done
done
