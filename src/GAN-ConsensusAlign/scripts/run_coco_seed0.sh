#!/usr/bin/env bash
set -euo pipefail

# Run from the ConsensusAlign repository root.
OUT="outputs/gan_consensusalign/seed0"
python src/GAN-ConsensusAlign/run.py fit \
  --manifest configs/coco_train.json \
  --output "${OUT}/model.pt" \
  --seed-index 0 \
  --config src/GAN-ConsensusAlign/configs/default.json \
  --device cuda:0

python src/GAN-ConsensusAlign/run.py evaluate \
  --manifest configs/coco_val.json \
  --model "${OUT}/model.pt" \
  --output "${OUT}/alignment.json" \
  --device cuda:0
