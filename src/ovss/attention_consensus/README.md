# AH-ConsensusAlign: Attention Head-based ConsensusAlign for OVSS

This add-on implements the first runnable AH-ConsensusAlign protocol for the
`Ocean-kang/ConsensusAlign` repository. It is designed to be copied into
`src/ovss/attention_consensus/`.

## 1. Design and non-negotiable protocol

- **E0**: same DINOv2 ViT-B/14-Reg at 448px, `mean(x_norm_patchtokens)`, matching the repository's existing `ovss/extract_dino448.py` pooling. An additional CLS-only manifest is emitted as an optional control.
- **E1**: arithmetic mean of the 12 L2-normalized attention-head pooled features,
  followed by L2 normalization. It is one visual view.
- **E2**: 12 independent attention-head pooled features as 12 visual views.
- **E3**: optional 3/6/9/12-head sensitivity manifests (`--include-e3`).
- Text: five original MSCOCO captions per image encoded independently by
  `sentence-transformers/all-mpnet-base-v2`, stored as `[N,5,768]`.
- Every attention-head view is computed as a CLS-to-patch attention-weighted
  sum of final-layer `x_norm_patchtokens`. Register tokens are excluded from
  patch attention. The attention softmax is applied only over patch keys.
- Features are stored as FP16. ConsensusAlign's existing loader performs the
  original caption reduction: normalize each caption, average over captions,
  then normalize the mean.
- Training calls the original `consensusalign.data.fitting_data(...,
  num_pairs=0)` and `ConsensusAlign.fit(..., anchors=None)`. It does not
  implement another alignment algorithm.

The manifest uses `layout="paired-corpus"` only because the original
`fitting_data()` uses that storage convention to generate its unpaired split.
The training split is **not paired**: one seeded permutation is divided into
disjoint vision and text halves. No image ID may occur on both sides.

## 2. Placement

Unzip the delivered archive into the repository's `src/ovss/` directory:

```bash
cd /home/master/software/oymk/consensusalign
unzip -o ah_consensusalign_attention_head.zip -d src/ovss/
```

Expected layout:

```text
ConsensusAlign/
└── src/
    ├── consensusalign/                 # unchanged
    └── ovss/
        ├── dino_backend.py             # existing
        ├── inference.py                # existing
        └── attention_consensus/        # new
            ├── extraction/
            ├── data/
            ├── training/
            ├── segmentation/
            ├── configs/
            └── scripts/
```

From the repository root, activate the same Conda environment in which
ConsensusAlign and the existing OVSS code already run:

```bash
conda activate <your-consensusalign-env>
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m ovss.attention_consensus.training.train_consensus --help
```

No `pyproject.toml` or `src/consensusalign/` modification is required.
Dependencies used by the add-on are PyTorch, torchvision, Pillow, tqdm and
Transformers. The existing repository's DINOv2/MPNet dependencies are reused.

## 3. Inspect your actual COCO paths first

Do not assume the symlink layout. Locate the actual files:

```bash
find data -type f \( -name 'captions_train2014.json' -o -name 'captions_val2014.json' \)
find data -type d \( -name 'train2014' -o -name 'val2014' \)
```

Set paths to the real locations. `COCO_IMAGE_ROOT` must be the directory
containing the image filenames stored in the COCO annotations, usually
`.../train2014` or `.../val2014`.

## 4. Extract training features

Example (adjust paths to your server):

```bash
export SPLIT=train
export COCO_CAPTIONS_JSON=data/annotations/captions_train2014.json
export COCO_IMAGE_ROOT=data/train2014
export OUT_DIR=data/ovss/attention_consensus/train
export DEVICE=cuda:2
export BATCH_SIZE=16
export WORKERS=8

bash src/ovss/attention_consensus/scripts/run_extract.sh
```

Outputs:

```text
data/ovss/attention_consensus/train/
├── train_index.json
└── features/
    ├── global_cls.pt
    ├── global_cls.pt.meta.json
    ├── head00.pt ... head11.pt
    ├── head00.pt.meta.json ... head11.pt.meta.json
    └── mpnet_captions.pt
       mpnet_captions.pt.meta.json
```

The extraction scripts use batch shards and can resume. If changing the image
index, DINO checkpoint, resolution, MPNet checkpoint or max text length, use a
new output directory or set `OVERWRITE=1` when running the extraction wrapper (or
pass `--overwrite` to the relevant Python command).
The index builder sorts images by ascending COCO image ID and requires exactly
five non-empty captions per image. Manifest validation checks both ordered image IDs
and the five ordered caption IDs for the MPNet tensor. It fails loudly instead of silently
truncating images with an unexpected caption count.

For a separate validation split, repeat the same command with:

```bash
export SPLIT=val
export COCO_CAPTIONS_JSON=data/annotations/captions_val2014.json
export COCO_IMAGE_ROOT=data/val2014
export OUT_DIR=data/ovss/attention_consensus/val
bash src/ovss/attention_consensus/scripts/run_extract.sh
```

## 5. Build E0/E1/E2 manifests

The MPNet tensor is created by the extraction script inside `features/`, so no
manual copy is needed:

```bash
python -m ovss.attention_consensus.extraction.build_manifest \
  --image-index data/ovss/attention_consensus/train/train_index.json \
  --features-dir data/ovss/attention_consensus/train/features \
  --out-dir configs/attention_consensus/train

python -m ovss.attention_consensus.extraction.build_manifest \
  --image-index data/ovss/attention_consensus/val/val_index.json \
  --features-dir data/ovss/attention_consensus/val/features \
  --out-dir configs/attention_consensus/val
```

Optional E3 manifests:

```bash
python -m ovss.attention_consensus.extraction.build_manifest \
  --image-index data/ovss/attention_consensus/train/train_index.json \
  --features-dir data/ovss/attention_consensus/train/features \
  --out-dir configs/attention_consensus/train \
  --include-e3
```

The builder verifies each tensor's `.meta.json` image-ID list against the
authoritative index before writing any manifest.

## 6. Strict unpaired validation

Run this before every experiment:

```bash
python -m ovss.attention_consensus.data.validate_unpaired \
  --manifest configs/attention_consensus/train/e2_independent_heads.json \
  --seed-index 0 \
  --out outputs/ah_consensusalign/e2/seed_0/unpaired_validation.json
```

Expected terminal summary:

```text
PASS | N=... | vision=... | text=... | intersection=0 | paired_anchors=0 | seed=...
```

The validator checks:
1. All visual heads and text rows have the exact same ordered COCO image IDs.
2. Each tensor's actual row count agrees with its metadata and index.
3. The split uses the same `Randomness(seed).permutation(N)` as the original
   `fitting_data()`.
4. Vision and text image-ID sets are disjoint.
5. `num_pairs=0`, `paired_x=None`, `paired_y=None`.

The training script repeats these checks and compares its split indices with
the original `fitting_data()` output before calling `ConsensusAlign.fit()`.
Each run directory contains `model.pt`, `config.json`, `run.json`,
`history.json` (stage-level events only; the upstream WP API does not expose
iteration losses), and exported native maps under `native_mappings/`.

## 7. Train E0, E1 and E2

One seed first:

```bash
for EXP in e0_global_mean_patch e1_mean_head e2_independent_heads; do
  python -m ovss.attention_consensus.training.train_consensus \
    --manifest "configs/attention_consensus/train/${EXP}.json" \
    --output "outputs/ah_consensusalign/${EXP}/seed_0/model.pt" \
    --seed-index 0 \
    --latent-dim 768 \
    --clusters 30 \
    --restarts 30 \
    --batch-size 10000 \
    --iterations 100 \
    --threads 4
done
```

Or run the shell wrapper:

```bash
export TRAIN_MANIFEST_DIR=configs/attention_consensus/train
export OUTPUT_ROOT=outputs/ah_consensusalign
export SEED_INDICES="0"          # later use "0 1 2 3 4"
bash src/ovss/attention_consensus/scripts/run_train.sh
```

The primary E0/E1/E2 comparison uses mean-patch global features, mean-head
features and independent heads. The optional `e0_global_cls.json` can be trained
separately if CLS-only is also of interest. All main E0/E1/E2 runs use the same
COCO image index, text features, split seed, latent dimension and WP settings.
The only intended difference is the visual view construction.

## 8. Paired validation: alignment and retrieval

Validation pairs are used only here, never during fitting:

```bash
for EXP in e0_global_mean_patch e1_mean_head e2_independent_heads; do
  python -m ovss.attention_consensus.training.evaluate_alignment \
    --model "outputs/ah_consensusalign/${EXP}/seed_0/model.pt" \
    --manifest "configs/attention_consensus/val/${EXP}.json" \
    --out "outputs/ah_consensusalign/${EXP}/seed_0/alignment.json"
done
```

Each visual view reports:
- FOSCTTM and Mean Rank on one normalized five-caption mean per image.
- Image-to-Text and Text-to-Image R@1/R@5/R@10 using all five caption vectors.

The validation image-index metadata is checked before evaluation. The paired
correspondence is accessed only by the evaluation metrics.

## 9. Head geometry diagnostics

For E2:

```bash
python -m ovss.attention_consensus.training.analyze_heads \
  --model outputs/ah_consensusalign/e2_independent_heads/seed_0/model.pt \
  --manifest configs/attention_consensus/train/e2_independent_heads.json \
  --out outputs/ah_consensusalign/e2_independent_heads/seed_0/head_geometry.json
```

The report includes pairwise head linear CKA, `1 - mean CKA` diversity,
native-factor cosine similarity, pooled PCA retained energy and relative
per-head projected-energy contributions. These are diagnostics, not evidence
that local geometry or dense transferability is already established.

## 10. OVSS evaluation (E2/E3 only)

First encode class prompts with the repository's existing MPNet encoder:

```bash
python -m ovss.encode_text \
  --classes-file src/ovss/configs/voc20.json \
  --out outputs/ah_consensusalign/text/voc20_mpnet.pt \
  --device cuda:2
```

Then evaluate the independent-head model:

```bash
python -m ovss.attention_consensus.segmentation.evaluate_ovss \
  --model outputs/ah_consensusalign/e2_independent_heads/seed_0/model.pt \
  --text-features outputs/ah_consensusalign/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root data \
  --device cuda:2 \
  --readout hybrid \
  --tau 0.1 \
  --attention-weight 0.2 \
  --out outputs/ah_consensusalign/e2_independent_heads/seed_0/voc20_hybrid.json
```

Readouts:
- `attention`: exact class-conditioned head localization
  `M[p,c] = sum_h softmax_h(s[h,c]/tau) * A[h,p]`.
- `dense`: apply each head's native map to raw patch tokens, then fuse
  class-conditionally using the same head weights.
- `hybrid`: z-score the dense patch similarities and localization maps across
  patch positions, then add `attention_weight * localization_z`.

The dense readout is explicitly a transferability hypothesis: head-level
attention-pooled features and raw patch tokens have different distributions.
This module reuses the existing `OVSSPredictor.predict_image()` sliding-window
geometry and `DINOv2Reg.encode()` attention extraction. It does not modify the
existing OVSS files.

AH-ConsensusAlign v1 deliberately leaves attention cleaning and PAMR disabled.
The evaluation JSON records those switches as disabled/not enabled. Add these
only as separate, controlled ablations after E0/E1/E2 are established.

## 11. Resource notes

For 82,783 train images, FP16 storage is approximately:

| Artifact | Approximate size |
|---|---:|
| One `[N,768]` view | 121 MiB |
| 12 independent heads | 1.42 GiB |
| Global CLS view | 121 MiB |
| Five MPNet captions `[N,5,768]` | 605 MiB |
| Mean-head view | 121 MiB |
| **Total final train features** | **about 2.25 GiB** |

Temporary DINO batch shards are removed after successful finalization. Leave
additional free space for validation features and checkpoints.

DINO extraction uses GPU memory; start with `BATCH_SIZE=8` or `16` on a 24GB
card and increase only after a smoke run. MPNet extraction also uses the
selected device. The original ConsensusAlign fitting implementation loads
float32 feature matrices and performs its geometric fitting on CPU; reserve
several GB of host RAM for E2, and keep the existing WP thread settings
consistent across baselines. Actual wall time depends on image storage,
Torch/CUDA build, batch size and WP solver behavior, so measure a small
representative run before launching all seeds.

## 12. Important implementation boundaries

- No edits to `src/consensusalign/`.
- No new trainable modules, adapters, MLPs or InfoNCE.
- No paired training rows, anchor pairs or paired fine-tuning.
- E0 is explicitly **mean(x_norm_patchtokens)**, matching the repository's
  existing `ovss/extract_dino448.py`. `x_norm_clstoken` is saved and manifested
  separately as `e0_global_cls`; it is never mislabeled as patch mean.
- E1 and E2 use the exact same extracted head features.
- E3 is optional and selects evenly spaced head indices deterministically.
- `PAMR`, attention cleaning, and per-class IoU analysis beyond the current
  evaluator are not added as hidden post-processing.
- This add-on is source-compatible with the inspected public repository
  layout. The actual server's data paths, Conda package versions and DINO
  checkpoint cache must still be verified on the target machine.
