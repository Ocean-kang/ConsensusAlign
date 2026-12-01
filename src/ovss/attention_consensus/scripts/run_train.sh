#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${TRAIN_MANIFEST_DIR:?Set TRAIN_MANIFEST_DIR containing e0_global_mean_patch.json, e1_mean_head.json, e2_independent_heads.json}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
SEED_INDICES="${SEED_INDICES:-0}"
DEVICE_UNUSED="${DEVICE:-cpu}"
LATENT_DIM="${LATENT_DIM:-768}"
CLUSTERS="${CLUSTERS:-30}"
RESTARTS="${RESTARTS:-30}"
BATCH_SIZE="${WP_BATCH_SIZE:-10000}"
ITERATIONS="${WP_ITERATIONS:-100}"
THREADS="${THREADS:-4}"

for EXP in e0_global_mean_patch e1_mean_head e2_independent_heads; do
  for SEED_INDEX in $SEED_INDICES; do
    OUT="$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/model.pt"
    python -m ovss.attention_consensus.data.validate_unpaired \
      --manifest "$TRAIN_MANIFEST_DIR/$EXP.json" \
      --seed-index "$SEED_INDEX" \
      --out "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/unpaired_validation.json"
    python -m ovss.attention_consensus.training.train_consensus \
      --manifest "$TRAIN_MANIFEST_DIR/$EXP.json" \
      --output "$OUT" \
      --seed-index "$SEED_INDEX" \
      --latent-dim "$LATENT_DIM" \
      --clusters "$CLUSTERS" \
      --restarts "$RESTARTS" \
      --batch-size "$BATCH_SIZE" \
      --iterations "$ITERATIONS" \
      --threads "$THREADS"
  done
done
