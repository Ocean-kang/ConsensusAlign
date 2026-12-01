
# ConsensusAlign-G2L: Global-to-Local Correspondence Distillation

This is an isolated experiment package. Copy only this directory into
`ConsensusAlign/src/consensusalign_g2l/`. It does not modify
`src/consensusalign/`, `src/ovss/`, `pyproject.toml`, manifests, or existing
OVSS checkpoints.

## 1. Research target

Use an existing, frozen ConsensusAlign mapping as a global structural Teacher.
Train a small Student that maps DINOv2-Reg Patch/Head features and contextual
MPNet Phrase features into a dense shared space.

The experiment tests whether global cross-modal geometry learned from unpaired
encoder collections can guide local Patch-to-Concept correspondence.

### Teacher

- Loads an existing checkpoint with `ConsensusAlign.load`.
- Reuses `ConsensusAlign.interface(vision_name, text_name)`.
- Computes a batch image-text similarity matrix.
- Converts it to a balanced Sinkhorn plan.
- Remains frozen. The Global Mapping is not applied to Patch features.

### Student

- Reuses `ovss.dino_backend.DINOv2Reg.encode` for DINOv2-Reg patch tokens and
  last-layer CLS-to-Patch attention maps.
- Uses Attention maps as Head-specific local priors and computes Head Region
  Embeddings by attention-weighted pooling of Patch tokens.
- Uses contextual MPNet phrase-span embeddings prepared from COCO captions.
- Trains only two small projectors. DINO and MPNet backbones remain frozen.

### Strict unpaired protocol

The training script reads `rows["vision"]` and `rows["text"]` from the
ConsensusAlign checkpoint. The official reproduction runner stores these
disjoint halves in the checkpoint. If absent, the same deterministic split is
reconstructed from the checkpoint seed and the paired-corpus manifest.

Every batch independently samples image rows from the vision half and text
rows from the text half. The script checks that the two pools and every sampled
batch have zero row overlap. It never uses the original image-caption identity
as a training target.

## 2. Package layout

```text
src/consensusalign_g2l/
  __init__.py
  teacher.py
  losses.py
  models.py
  features.py
  prepare_text.py
  train.py
  evaluate.py
  configs/coco_g2l.json
  scripts/run_coco_g2l.sh
  tests/
```

The package imports existing `consensusalign` and `ovss` APIs rather than
copying their mapping, DINO backend, image-index, text prototype, or mIoU code.

## 3. Requirements

Use the same Conda environment in which your ConsensusAlign OVSS baseline
already runs. From the repository root:

```bash
conda activate <your-consensusalign-env>
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

The current OVSS pipeline already requires PyTorch, torchvision, Pillow,
transformers and tqdm. Do not reinstall PyTorch/torchvision if they already
work together. If needed, install only missing packages:

```bash
pip install transformers Pillow tqdm
```

The first DINOv2 or MPNet run may download pretrained weights if they are not
already cached.

## 4. Required inputs

The default commands assume the existing Stage-A OVSS artifacts:

```text
outputs/ovss/consensusalign_dino448_mpnet.pt
data/ovss/dinov2_b448_reg_mean.pt
data/ovss/coco_train2014_image_index.json
configs/coco_train.json
data/coco2014/annotations/captions_train2014.json
data/coco2014/train2014/
```

Adjust paths to your actual server layout.

Important contracts:

1. `dinov2_b448_reg_mean.pt` must have exactly the same row order as the
   `image_index`. This is the global image feature used by the attached
   `dinov2_b448_reg` Teacher interface.
2. `configs/coco_train.json` must provide the global `mpnet` features used by
   the existing Teacher mapping.
3. The image-index order must match the row order of the ConsensusAlign
   features. Matching row counts alone do not prove matching image identity.
4. The concept cache is generated from the same `image_index` and stores
   contextual MPNet Phrase features as `[N,K,768]`, plus a `[N,K]` mask.
5. The Teacher checkpoint must contain the requested `vision_name` and
   `text_name`. For the attached Stage-A checkpoint, use
   `dinov2_b448_reg` and `mpnet`.

If you have not created the image index yet, use the existing repository tool:

```bash
python -m ovss.make_image_index \
  --coco-json data/coco2014/annotations/captions_train2014.json \
  --base-manifest configs/coco_train.json \
  --order as-stored \
  --out data/ovss/coco_train2014_image_index.json
```

Only use `--order as-stored` if that is the original feature-row order. If the
feature release used another order, recover and use that exact order.

## 5. Prepare phrase/concept features

This step uses the MPNet model already used by the repository. It encodes each
whole caption once, then mean-pools the contextual last-hidden-state tokens
covered by each candidate phrase span.

The default phrase candidate extractor is dependency-free and uses contiguous
1-3 gram spans with stopword filtering. It is a weak concept proposal
mechanism, not a gold noun-phrase parser. It can later be replaced by a
CoCu/ECSD phrase cache without changing the Student or Trainer interfaces.

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python -m consensusalign_g2l.prepare_text \
  --coco-json data/coco2014/annotations/captions_train2014.json \
  --image-index data/ovss/coco_train2014_image_index.json \
  --out data/ovss/coco_train2014_mpnet_concepts.pt \
  --device cuda:2 \
  --batch-size 128 \
  --max-concepts 12
```

Output:

- `concepts`: `[N,12,768]`, fp16
- `mask`: `[N,12]`, bool
- `phrases`: phrase strings for inspection
- `metadata`: model, row order and image-index SHA256

The cache is independent of the trainable Student and can be reused across
seeds and ablations.

## 6. Train the Student

For the attached Stage-A checkpoint:

```bash
python -m consensusalign_g2l.train \
  --teacher-model outputs/ovss/consensusalign_dino448_mpnet.pt \
  --train-manifest configs/coco_train.json \
  --teacher-vision-key dinov2_b448_reg \
  --teacher-text-key mpnet \
  --teacher-image-features data/ovss/dinov2_b448_reg_mean.pt \
  --image-index data/ovss/coco_train2014_image_index.json \
  --image-root data/coco2014/train2014 \
  --text-concepts data/ovss/coco_train2014_mpnet_concepts.pt \
  --out outputs/g2l/seed123 \
  --device cuda:2 \
  --epochs 10 \
  --steps-per-epoch 500 \
  --batch-size 8 \
  --workers 8 \
  --lambda-klot 1.0 \
  --lambda-local 0.5
```

The DINOv2-Reg backbone is run online and frozen. This avoids writing a huge
`[N,1024,768]` patch cache. The trainable parameters are only the visual and
text projectors. Training defaults are loaded from
`src/consensusalign_g2l/configs/coco_g2l.json`; explicit CLI arguments override
those defaults.

Outputs:

```text
outputs/g2l/seed123/
  run_config.json
  train.jsonl
  summary.json
  best.pt
  last.pt
```

For a first smoke run, use `--epochs 1 --steps-per-epoch 5 --batch-size 2`.
This checks data loading, the Teacher interface, DINO extraction, Sinkhorn and
backpropagation. It is not a meaningful performance result.

### If using the original non-attached checkpoint

If your checkpoint contains `dinov2_b` rather than `dinov2_b448_reg`, use:

```bash
--teacher-vision-key dinov2_b
```

and omit `--teacher-image-features`. The script then loads that feature from
`configs/coco_train.json`. The Student still uses DINOv2-Reg patch features.

## 7. OVSS evaluation

Create class-name phrase features with the G2L encoder. This uses the same
contextual MPNet span-pooling convention as the training concept cache, rather
than the sentence-level prototypes used by the original Global Mapping
baseline:

```bash
python -m consensusalign_g2l.encode_classes \
  --dataset-config src/ovss/configs/voc20.json \
  --out outputs/g2l/text/voc20_mpnet_phrase.pt \
  --device cuda:2
```

Evaluate the trained Student:

```bash
python -m consensusalign_g2l.evaluate \
  --model outputs/g2l/seed123/best.pt \
  --text-features outputs/g2l/text/voc20_mpnet_phrase.pt \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root data \
  --device cuda:2 \
  --attention-weight 0.2 \
  --out outputs/g2l/eval/voc20_seed123.json
```

Use `--max-images 8` only for a pipeline smoke test. For final evaluation,
remove the limit and use the same benchmark split, class prompts and inference
geometry as the existing `ovss.evaluate` baseline.

The Student evaluator reuses the existing OVSS DINO backend, dataset config,
mask remapping and confusion-matrix implementation.

## 8. Recommended ablations

| Run | Setting | What it tests |
|---|---|---|
| G0 | Existing `ovss.evaluate` baseline | Current Global Mapping dense-transfer baseline |
| G1 | Student, `--no-attention --lambda-local 0` | Global KLOT without Head prior |
| G2 | Student, attention enabled, `--lambda-local 0` | Contribution of Attention Head priors |
| G3 | Student, attention enabled, `--lambda-local 0.5` | Full Global-to-Local distillation |

Keep the same Teacher checkpoint, train split, concept cache, number of steps,
Student dimensions and random seeds. Run at least three seeds for final claims.

## 9. Diagnostics and falsification criteria

Inspect `train.jsonl` and compare:

- Teacher confidence and confident-row/column fractions
- KLOT and local relation losses
- Global retrieval / FOSCTTM on an independent unpaired evaluation split
- Patch-to-Concept localization, using COCO boxes or masks only for evaluation
- VOC20, Context59, ADE20K and COCO-Stuff mIoU

A higher global retrieval score alone does not prove local correspondence.
The central claim requires improvement in independent local localization or
dense OVSS, not merely a lower Teacher-Student OT divergence.

## 10. Tests

From repository root:

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m pytest src/consensusalign_g2l/tests -q
```

The tests cover Sinkhorn marginals, finite distillation gradients, local
similarity tensor shapes, projector gradients and dense class scoring.

## 11. Resource notes

Start with one GPU, `batch_size=8`, `steps_per_epoch=100-200` and one epoch.
The local similarity tensor scales approximately with `B_image * B_text *
Patches * Concepts`; increase batch size only after the smoke run fits memory.
The DINO backbone is frozen, but it is evaluated online each step. Do not
precompute all 1024x768 patch tokens for the full COCO corpus unless you have a
specific storage/compression plan.
