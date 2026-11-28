# ConsensusAlign-OVSS v1

This package adds a first, deliberately small OVSS baseline under `src/ovss/`.
It does not modify `src/consensusalign/`, `pyproject.toml`, the original
ConsensusAlign checkpoint, or the original data manifests.

## What this version implements

1. DINOv2 ViT-B/14 Reg at 448x448, with 32x32 patch features.
2. A new 448px DINO visual native factor attached to an existing
   ConsensusAlign checkpoint. The original visual/text PCA bases and bridge `C`
   remain fixed.
3. MPNet class text prototypes using the 18 prompt templates documented by
   ConsensusAlign.
4. Patch-to-text zero-shot dense prediction.
5. Optional class-conditioned DINO attention-head refinement inspired by
   Talk2DINO.
6. Sliding-window mIoU evaluation using the Talk2DINO test geometry
   `(max_width=2048, crop=448, stride=224)`.

This is the Stage-A baseline (Dense Transfer + optional Attention Refinement).
It intentionally does not train a Region Adapter or mine pseudo image-text
pairs yet. First establish whether the global native mapping transfers to
patch-level semantics.

## 0. Repository placement

Unzip the archive and copy its `src/ovss/` directory into the root of your
ConsensusAlign checkout:

```text
ConsensusAlign/
├── configs/
├── data -> /your/shared/data
├── outputs/
├── src/
│   ├── consensusalign/
│   └── ovss/                 # copy this directory here
└── ...
```

All newly added Python code stays inside `src/ovss/`. No `pyproject.toml`
change is required. From the repository root:

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

Use the same Conda environment in which `consensusalign` works. Optional
dependencies:

```bash
pip install Pillow transformers tqdm
```

`torchvision` must match the PyTorch/CUDA build already installed in your
environment. If `import torchvision` works, do not reinstall it blindly.


The MPNet model is `sentence-transformers/all-mpnet-base-v2`. DINOv2 is loaded
through `torch.hub` as `dinov2_vitb14_reg`. The first run may download model
weights unless they are already cached.

## 1. Check your existing ConsensusAlign checkpoint and data

Choose one seed checkpoint produced by the official reproduction runner. For
seed index 0, the default path is:

```text
outputs/coco/seed_00/anchors_0000/model.pt
```

Your actual output directory may differ. Set `MODEL` to the real path.

```bash
export MODEL=outputs/coco/seed_00/anchors_0000/model.pt
python -m ovss.check_env \
  --train-manifest configs/coco_train.json \
  --model "$MODEL" \
  --data-root data
```

The checkpoint should contain `state["seed"]` and ideally
`state["rows"]["vision"]`. The attachment script can reconstruct the original
seeded split if the saved rows are absent.

## 2. Build the COCO image row index

The new 448px DINO feature file must use exactly the same image order as the
original `dinov2_b` feature tensor referenced by `configs/coco_train.json`.

Example paths (adjust to the actual contents of your `ConsensusAlign/data`
symlink):

```bash
python -m ovss.make_image_index \
  --coco-json data/coco2014/annotations/captions_train2014.json \
  --base-manifest configs/coco_train.json \
  --order as-stored \
  --out data/ovss/coco_train2014_image_index.json
```

The script checks the number of rows. **Matching row count is not proof of
matching image identity/order.** Use the same annotation/index order that was
used when the public ConsensusAlign DINOv2 feature file was created. If the
feature release used image-id-sorted rows, use `--order image-id`. Do not guess.
If you cannot verify the order, stop here and recover the original image-id
list before fitting the attachment.

## 3. Extract the 448px DINOv2-Reg global features

This extraction only saves the mean of the 1024 normalized patch tokens for
each COCO training image. It does not save all dense maps, so storage remains
small (about 120-130 MB in fp16 for 82,783 images).

```bash
python -m ovss.extract_dino448 \
  --image-index data/ovss/coco_train2014_image_index.json \
  --image-root data/coco2014/train2014 \
  --base-manifest configs/coco_train.json \
  --out data/ovss/dinov2_b448_reg_mean.pt \
  --device cuda:2 \
  --batch-size 16 \
  --workers 8
```

The output has shape `[N,768]` and a `.meta.json` sidecar. The image index is
consumed in its listed order. Do not use `--limit` for the final attachment.

If your COCO images are directly under `data/train2014`, change `--image-root`
accordingly. The `file_name` entries in the image index are resolved relative
to `--image-root`.

## 4. Attach the 448px DINO encoder to the existing bridge

```bash
python -m ovss.attach_dino \
  --model "$MODEL" \
  --train-manifest configs/coco_train.json \
  --features data/ovss/dinov2_b448_reg_mean.pt \
  --name dinov2_b448_reg \
  --source-vision-key dinov2_b \
  --text-key mpnet \
  --out outputs/ovss/consensusalign_dino448_mpnet.pt \
  --interface-out outputs/ovss/dinov2_b448_mpnet.interface.pt \
  --order-verified
```

`--order-verified` is an explicit confirmation that row `i` in the new feature
file is the same COCO image as row `i` in the original manifest. The script
reconstructs the exact fitting half from the checkpoint seed, checks saved
indices if present, and attaches only those rows.

The operation changes only the new visual encoder's mean/native factor. The
existing shared PCA basis, text basis, and bridge `C` are not refitted.

## 5. Encode the VOC20 text prototypes

```bash
python -m ovss.encode_text \
  --classes-file src/ovss/configs/voc20.json \
  --out outputs/ovss/text/voc20_mpnet.pt \
  --device cuda:2
```

`encode_text.py` accepts either a JSON file containing a `classes` array or a
plain text file with one class name per line. The supplied VOC20 config is a
JSON object, so the script reads its `classes` field.

## 6. Run VOC20 evaluation

```bash
python -m ovss.evaluate \
  --model outputs/ovss/consensusalign_dino448_mpnet.pt \
  --text-features outputs/ovss/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root data \
  --device cuda:2 \
  --attention-weight 0.0 \
  --out outputs/ovss/eval/voc20_dense.json
```

This is A1: Dense Patch-to-Text with no attention refinement.

Then run A2:

```bash
python -m ovss.evaluate \
  --model outputs/ovss/consensusalign_dino448_mpnet.pt \
  --text-features outputs/ovss/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root data \
  --device cuda:2 \
  --attention-weight 0.2 \
  --out outputs/ovss/eval/voc20_dense_attention.json
```

For a quick pipeline smoke test, add `--max-images 8`. Do not report that result
as benchmark mIoU.

The evaluator uses the VOC20 protocol: raw VOC label 0 (background) is ignored,
raw labels 1..20 map to the 20 foreground classes, and 255 remains ignore.
Use `voc21.json` if you explicitly want background as a 21st class.

## 7. Custom-image prediction

After creating text prototypes for your desired class list:

```bash
python -m ovss.predict \
  --image path/to/image.jpg \
  --model outputs/ovss/consensusalign_dino448_mpnet.pt \
  --text-features outputs/ovss/text/voc20_mpnet.pt \
  --out outputs/ovss/predictions/example.png \
  --device cuda:2 \
  --attention-weight 0.2
```

The saved PNG contains integer class IDs, not a color palette.

## 8. Other Talk2DINO-style benchmarks

Templates are included for:

- `context59.template.json`
- `ade150.template.json`
- `coco_stuff171.template.json`

They use the same folder conventions as the Talk2DINO evaluation configs.
For Context59/ADE/COCO-Stuff, class names can be loaded from the corresponding
MMseg dataset class if that class is available in your environment; otherwise
provide a `classes_file`. Verify each benchmark's raw mask ID mapping before
evaluation. In particular, COCO-Stuff releases may differ in label encoding;
set `label_map` or `mask_label_offset` to match the exact annotations.

Example after verifying the mask encoding and MMseg class availability:

```bash
cp src/ovss/configs/context59.template.json src/ovss/configs/context59.json
python -m ovss.encode_text \
  --dataset-config src/ovss/configs/context59.json \
  --out outputs/ovss/text/context59_mpnet.pt \
  --device cuda:2
python -m ovss.evaluate \
  --model outputs/ovss/consensusalign_dino448_mpnet.pt \
  --text-features outputs/ovss/text/context59_mpnet.pt \
  --dataset-config src/ovss/configs/context59.json \
  --data-root data \
  --device cuda:2 \
  --attention-weight 0.2 \
  --out outputs/ovss/eval/context59.json
```

For ADE/COCO-Stuff without a split file, all `image_ext` files in `image_dir`
are evaluated and the corresponding mask is expected to have the same stem.
Use `--dataset-config` with `encode_text.py` for these configs as well; it reads
the ordered class names from MMseg when the configured dataset class is available.

## 9. Experimental controls and interpretation

Run at least:

| ID | `attention-weight` | Meaning |
|---|---:|---|
| A1 | 0.0 | Dense transfer only |
| A2 | 0.2 | Dense transfer + class-conditioned DINO attention |

Use the same attached checkpoint, text prototypes, image split and inference
geometry for both runs. For final comparisons, use all validation images and
at least three ConsensusAlign seeds.

Important interpretation: A good global alignment score does not guarantee
good Patch-to-Text alignment. This package is designed to measure that gap
before adding pseudo-pair mining or a trainable region adapter.

## Troubleshooting

- `No module named ovss`: run from the ConsensusAlign root and export
  `PYTHONPATH="$PWD/src:$PYTHONPATH"`.
- `No module named consensusalign`: activate the environment where the
  ConsensusAlign project is installed (`pip install -e .` if needed).
- `get_last_selfattention` missing: run A1 with `--attention-weight 0.0`, or
  ensure the official DINOv2 hub model is being loaded.
- DINO model download unavailable: point `--hub-repo` to a local DINOv2 repo
  checkout that `torch.hub.load` can use.
- `source feature rows != image-index rows`: wrong annotation split or index.
- `checkpoint row indices do not match`: use the exact training manifest and
  checkpoint seed used for the original fit.
- `text prototype dimension != 768`: use all-mpnet-base-v2, not Qwen or CLIP.
  Qwen/CLIP require a separately attached text Encoder and matching native map.
