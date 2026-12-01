#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${INDEX:?Set INDEX to train_index.json or val_index.json}"
: "${FEATURES_DIR:?Set FEATURES_DIR containing global_cls.pt, head00..11.pt and mpnet_captions.pt}"
: "${MANIFEST_DIR:?Set MANIFEST_DIR for generated manifests}"
EXTRA=()
if [[ "${INCLUDE_E3:-0}" == "1" ]]; then EXTRA+=(--include-e3); fi
python -m ovss.attention_consensus.extraction.build_manifest \
  --image-index "$INDEX" \
  --features-dir "$FEATURES_DIR" \
  --out-dir "$MANIFEST_DIR" \
  "${EXTRA[@]}"
