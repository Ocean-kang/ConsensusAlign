from __future__ import annotations

import torch
from torch.nn import functional as F


def uniform_confusion_loss(logits: torch.Tensor) -> torch.Tensor:
    """Cross-entropy to a uniform domain distribution (generator-side confusion)."""
    return -F.log_softmax(logits, dim=-1).mean(dim=-1).mean()


def instance_consistency(embeddings: list[torch.Tensor]) -> torch.Tensor:
    """Align same-item outputs from encoders within one modality."""
    stacked = torch.stack([F.normalize(x, dim=-1) for x in embeddings], dim=0)
    target = F.normalize(stacked.mean(dim=0).detach(), dim=-1)
    return (1.0 - F.cosine_similarity(stacked, target.unsqueeze(0), dim=-1)).mean()


def geometry_preservation(source: torch.Tensor, mapped: torch.Tensor) -> torch.Tensor:
    """Preserve within-batch cosine geometry while allowing a controlled adaptation."""
    source = F.normalize(source, dim=-1)
    mapped = F.normalize(mapped, dim=-1)
    source_gram = source @ source.T
    mapped_gram = mapped @ mapped.T
    mask = ~torch.eye(source.shape[0], dtype=torch.bool, device=source.device)
    return F.smooth_l1_loss(mapped_gram[mask], source_gram[mask])


def variance_floor_loss(source: torch.Tensor, mapped: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:
    """Penalize collapse relative to the input's feature-wise batch variation."""
    source_std = source.float().std(dim=0, unbiased=False).mean()
    mapped_std = mapped.float().std(dim=0, unbiased=False).mean()
    return F.relu(float(ratio) * source_std - mapped_std)


def identity_regularizer(source: torch.Tensor, mapped: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(mapped, source)


def relation_descriptors(z: torch.Tensor, count: int = 256) -> torch.Tensor:
    """Sample pair and triplet relations; no cross-modal item correspondence is used.

    Output columns:
      [pair cosine, pair Euclidean distance, triplet cosine(i,j),
       triplet cosine(i,k), triplet cosine(j,k)].
    """
    if z.ndim != 2 or z.shape[0] < 3:
        raise ValueError("relation_descriptors expects [batch>=3, dimension]")
    z = F.normalize(z, dim=-1)
    n = z.shape[0]
    device = z.device
    i = torch.randint(n, (count,), device=device)
    offset = torch.randint(1, n, (count,), device=device)
    j = (i + offset) % n
    k = torch.randint(n, (count,), device=device)
    invalid = (k == i) | (k == j)
    while invalid.any():
        k[invalid] = torch.randint(n, (int(invalid.sum().item()),), device=device)
        invalid = (k == i) | (k == j)

    pair_cos = (z[i] * z[j]).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    # Stable Euclidean distance.
    # Avoid sqrt(0) singular gradients when two normalized embeddings coincide.
    pair_dist = torch.linalg.vector_norm(
        z[i] - z[j], ord=2, dim=-1, keepdim=True
    )
    ij = (z[i] * z[j]).sum(-1, keepdim=True)
    ik = (z[i] * z[k]).sum(-1, keepdim=True)
    jk = (z[j] * z[k]).sum(-1, keepdim=True)
    return torch.cat([pair_cos, pair_dist, ij, ik, jk], dim=-1)
