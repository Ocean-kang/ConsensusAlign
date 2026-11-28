# Implementation notes

## Module map

- `gan_consensusalign/models.py`: per-encoder adapters, domain discriminator,
  identity-initialized cross-modal residual generators, relation discriminator.
- `gan_consensusalign/losses.py`: same-item, Gram geometry, variance-floor and
  pair/triplet relation descriptors.
- `gan_consensusalign/trainer.py`: alternating discriminator/generator updates.
- `gan_consensusalign/pipeline.py`: official data split -> two intra-modal GANs
  -> cross-modal relation GAN -> official ConsensusAlign fit -> checkpoint.
- `run.py`: standalone entry point. It adds the repository's `src/` folder to
  `sys.path`, so the official package can be imported without changing it.

## Why the final bridge is still the official solver

The extension feeds the adapted encoder feature dictionaries into
`ConsensusAlign.fit`. That function still performs the official modality
pooling/PCA and fits one Wasserstein-Procrustes bridge. The bridge is stored in
`checkpoint["consensus_state"]["bridge"]`. The per-encoder native factors are
retained by the official implementation and combine with that bridge at
inference.

## Initial hyperparameters

Defaults are intentionally moderate and exposed in `configs/default.json`.
The first full experiment should be preceded by a short 100-step run. If
discriminator accuracy stays near 100% and generator losses do not improve,
reduce discriminator learning rate or increase generator updates. If
discriminator accuracy collapses immediately while geometry loss grows, reduce
the adversarial weight.

## What this version does not do

- It does not fine-tune the foundation encoders.
- It does not use paired image-text anchors or pseudo-pair labels.
- It does not replace Wasserstein-Procrustes with a neural cross-modal mapper.
- It does not claim that equal relation distributions imply semantic alignment.
