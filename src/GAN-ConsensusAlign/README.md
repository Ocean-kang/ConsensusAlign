# GAN-ConsensusAlign

A self-contained research extension for the official
[Ocean-kang/ConsensusAlign](https://github.com/Ocean-kang/ConsensusAlign) repository.

**No upstream source file is modified.** Extract this folder into the repository's
`src/` directory so the final path is:

```text
ConsensusAlign/
└── src/
    ├── consensusalign/             # official package, unchanged
    └── GAN-ConsensusAlign/         # this extension
```

## 1. Research hypothesis

The extension tests whether pretrained encoders differ only by geometric
coordinate systems, or whether nonlinear structural adaptation is needed before
the unpaired vision-language bridge is estimated.

It contains three stages:

1. **Intra-modal GANs:** one independent multi-encoder adversarial system for
   vision and one for text. Encoder-specific MLP adapters map native features to
   a common dimension. A domain discriminator predicts encoder identity, while
   adapters try to make that identity uninformative. Same-item consistency,
   within-encoder geometry preservation and a variance floor protect structure.
2. **Cross-modal relation GAN:** two identity-initialized residual generators
   adapt the visual and textual consensus spaces. A discriminator sees only
   independently sampled pair/triplet geometry descriptors, not image-text
   pairs. The generators try to make the two relational descriptor distributions
   indistinguishable while preserving within-modality geometry.
3. **Original ConsensusAlign bridge:** the adapted features are passed to the
   unmodified `ConsensusAlign.fit`. Its concat-PCA pooling and
   Wasserstein-Procrustes solver estimate one shared latent bridge `C` (the
   research `W`). Existing native factors distribute that bridge to each
   vision/text encoder pair.

The cross-modal relation GAN does **not** infer pointwise image-text
correspondences. Matching relation-statistic distributions is only a structural
affinity hypothesis; the original unpaired WP solver remains responsible for
estimating the bridge.

## 2. Losses

For each modality, the intra-modal generator objective is:

\[
L_{\mathrm{intra}} =
\lambda_{\mathrm{adv}}L_{\mathrm{uniform\ domain}}
+\lambda_{\mathrm{inst}}L_{\mathrm{same\ item}}
+\lambda_{\mathrm{geom}}L_{\mathrm{Gram}}
+\lambda_{\mathrm{var}}L_{\mathrm{variance}}.
\]

- `uniform domain`: the encoder-ID discriminator is trained with ordinary
  cross-entropy; adapters minimize cross-entropy to a uniform encoder-ID
  distribution.
- `same item`: outputs for the same within-modality row are pulled toward a
  detached consensus target.
- `Gram`: each encoder's pairwise cosine geometry is preserved before/after its
  adapter.
- `variance`: output batch variation cannot collapse far below input variation.

For the cross-modal generator:

\[
L_{\mathrm{cross}} =
\lambda_{\mathrm{adv}}L_{\mathrm{uniform\ modality}}
+\lambda_{\mathrm{geom}}L_{\mathrm{Gram}}
+\lambda_{\mathrm{id}}L_{\mathrm{identity}}
+\lambda_{\mathrm{var}}L_{\mathrm{variance}}.
\]

The relation discriminator classifies modality from descriptors containing a
random pair's cosine/distance and a random triplet's three pairwise cosines.
Vision and text batches are sampled independently. No row-level cross-modal
matching, paired anchors, or pseudo-pair labels enter this GAN stage.

## 3. Data contract and no-pair guarantee

The extension reuses the official `consensusalign.data` loader and its
`fitting_data` split:

- In `paired-corpus` manifests, the seeded original corpus permutation is split
  into disjoint vision and text fitting rows, exactly as in the official
  ConsensusAlign training protocol.
- In `unpaired` manifests, each modality supplies its own rows.
- Within a modality, all encoder feature files must refer to the same items in
  the same row order. This is required for same-item consistency.
- At least two vision encoders and two text encoders are required.
- `num_pairs=0`, no anchors are passed to the WP solver.

The validation manifest may contain row-aligned image-caption pairs for
computing the official held-out alignment metric. These evaluation partners are
never used by GAN training or bridge fitting.

## 4. Install and smoke test

Run from the root of the ConsensusAlign repository, in the environment where
the official package is installed:

```bash
python -m pip install -e .
python src/GAN-ConsensusAlign/run.py smoke --device cpu
```

The smoke test creates tiny synthetic features, runs all three stages with a
small WP configuration, saves/reloads a checkpoint, and checks finite
similarities. It is a software check, not a performance result.

## 5. COCO training

First run one seed and inspect the logs:

```bash
python src/GAN-ConsensusAlign/run.py fit \
  --manifest configs/coco_train.json \
  --output outputs/gan_consensusalign/seed0/model.pt \
  --seed-index 0 \
  --config src/GAN-ConsensusAlign/configs/default.json \
  --device cuda:0
```

Evaluate on the official held-out manifest:

```bash
python src/GAN-ConsensusAlign/run.py evaluate \
  --manifest configs/coco_val.json \
  --model outputs/gan_consensusalign/seed0/model.pt \
  --output outputs/gan_consensusalign/seed0/alignment.json \
  --device cuda:0
```

For a short first GPU run, override the GAN steps and WP iterations:

```bash
python src/GAN-ConsensusAlign/run.py fit \
  --manifest configs/coco_train.json \
  --output outputs/gan_consensusalign/debug_seed0/model.pt \
  --seed-index 0 \
  --config src/GAN-ConsensusAlign/configs/default.json \
  --device cuda:0 \
  --intra-steps 100 \
  --cross-steps 100 \
  --batch-size 128 \
  --wp-iterations 10
```

After verifying the pipeline, use the default 1000/1000 GAN steps and the
official WP defaults. The first full run can be computationally expensive.
The feature tensors remain on CPU and are transferred in minibatches to the
selected device. The WP solver is the original CPU-side implementation.

To use a physical GPU other than the first visible device, for example GPU 2:

```bash
CUDA_VISIBLE_DEVICES=2 python src/GAN-ConsensusAlign/run.py fit \
  --manifest configs/coco_train.json \
  --output outputs/gan_consensusalign/seed0/model.pt \
  --seed-index 0 --device cuda:0
```

## 6. Five-seed protocol

Use a separate output directory for each seed:

```bash
for SEED_INDEX in 0 1 2 3 4; do
  python src/GAN-ConsensusAlign/run.py fit \
    --manifest configs/coco_train.json \
    --output outputs/gan_consensusalign/seed_${SEED_INDEX}/model.pt \
    --seed-index ${SEED_INDEX} \
    --config src/GAN-ConsensusAlign/configs/default.json \
    --device cuda:0

  python src/GAN-ConsensusAlign/run.py evaluate \
    --manifest configs/coco_val.json \
    --model outputs/gan_consensusalign/seed_${SEED_INDEX}/model.pt \
    --output outputs/gan_consensusalign/seed_${SEED_INDEX}/alignment.json \
    --device cuda:0
done
```

Aggregate seed-level means and sample standard deviations from the five
`alignment.json` files. Do not pool all pair cells as if they were independent
random seeds.

## 7. Ablations

Create copies of `configs/default.json` and modify only the listed field:

| Arm | Change | What it tests |
|---|---|---|
| A0 | Original `consensusalign fit` | Official baseline |
| A1 | `lambda_intra_adv = 0` | Does intra-modal adversarial confusion add value beyond instance/geometry losses? |
| A2 | `cross_steps = 0` | Does cross-modal structural GAN add value? |
| A3 | Full default | Complete proposed method |
| A4 | `lambda_cross_geometry = 0` | Does preserving within-modality geometry prevent harmful distribution matching? |

Use identical seeds, feature manifests, latent dimension and WP settings.
Ablations should be compared on FOSCTTM, mean rank, and (where relevant)
retrieval R@1. Also inspect discriminator accuracy, loss curves, and the
stability across seeds.

## 8. Expected artifacts

A fit writes:

```text
outputs/gan_consensusalign/seed0/
├── model.pt       # intra adapters + cross generators + original ConsensusAlign state
└── history.json   # per-stage GAN losses and discriminator accuracies
```

Evaluation writes `alignment.json` with the official `foscttm` and `mean_rank`
for every selected vision/text encoder pair. Classification and retrieval
manifests supported by the original evaluator are also supported.

## 9. Important limitations and falsification

1. **Marginal/relational matching is not semantic correspondence.** A relation
   discriminator can be fooled while the true cross-modal structure remains
   wrong. The WP bridge and held-out metrics must improve independently.
2. **Intra-modal row order is critical.** If encoder files are not aligned by
   sample ID, the instance-consistency objective becomes invalid.
3. **Adversarial collapse remains possible.** Geometry, variance and identity
   terms mitigate but do not mathematically eliminate it. Monitor effective
   rank/nearest-neighbor preservation in follow-up diagnostics.
4. **The nonlinear maps may be unnecessary.** If A1/A2/A3 do not beat the
   original baseline across seeds, the hypothesis is not supported.
5. **Cross-modal GAN may over-regularize.** If relation discriminator accuracy
   approaches 50% but FOSCTTM/R@1 worsens, indistinguishable relation statistics
   are not sufficient for useful alignment.
6. **This is a first implementable research prototype.** It is not a claim of
   improved benchmark performance or a reproduction of a published GAN method.

## 10. Source reuse

The implementation imports and reuses the official package:

- `consensusalign.data.read_manifest`, `fitting_data`, `load_features`
- `consensusalign.core.ConsensusAlign.fit`, `interface`
- `consensusalign.core.WPConfig`
- `consensusalign.evaluation.alignment_metrics`,
  `classification_metrics`, `retrieval_metrics`

No file under `src/consensusalign/` is copied or changed.
