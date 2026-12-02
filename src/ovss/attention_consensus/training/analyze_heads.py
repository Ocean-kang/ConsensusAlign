from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign, linear_cka
from consensusalign.data import load_features, read_manifest, seed_at
from consensusalign._wp.linalg import center_and_normalize

from ..common import validate_manifest_identity, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze head diversity and native-factor similarity.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-rows", type=int, default=8000)
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest.resolve())
    rows, index_sha = validate_manifest_identity(args.manifest, manifest)
    model = ConsensusAlign.load(args.model)
    pool = model.state["vision"]
    names = list(pool["order"])
    if len(names) < 2:
        raise ValueError("Head analysis requires at least two independent visual views")
    train_rows = model.state.get("rows", {}).get("vision")
    if train_rows is None:
        raise ValueError("Checkpoint does not store its fitting row indices")
    train_rows = torch.as_tensor(train_rows, dtype=torch.long)

    features = {}
    for name in names:
        if name not in manifest["vision"]:
            raise KeyError(f"Manifest is missing checkpoint visual view {name}")
        x = load_features(manifest["vision"][name])[train_rows]
        if len(x) > args.max_rows:
            x = x[torch.linspace(0, len(x) - 1, args.max_rows).long()]
        features[name] = x

    cka = {}
    factor_similarity = {}
    for a, b in itertools.combinations(names, 2):
        key = f"{a}__{b}"
        cka[key] = linear_cka(features[a], features[b])
        fa = pool["factors"][a].flatten()
        fb = pool["factors"][b].flatten()
        factor_similarity[key] = F.cosine_similarity(fa, fb, dim=0).item()

    centered = {
        name: center_and_normalize(features[name], pool["means"][name])
        for name in names
    }

    # Reconstruct the original ConsensusAlign concatenated PCA input.
    num_views = len(names)
    weighted_views = {
        name: pool["weights"][name] * centered[name] / (num_views ** 0.5)
        for name in names
    }

    joined = torch.cat([weighted_views[name] for name in names], dim=1)

    basis = pool["basis"]
    pool_mean = pool["mean"].reshape(1, -1)

    if basis.ndim != 2:
        raise ValueError(f"Expected 2D PCA basis, got {tuple(basis.shape)}")

    if basis.shape[0] != joined.shape[1]:
        raise ValueError(
            f"PCA basis input dimension {basis.shape[0]} "
            f"does not match concatenated feature dimension {joined.shape[1]}"
        )

    if pool_mean.shape[1] != joined.shape[1]:
        raise ValueError("PCA mean dimension does not match concatenated features")

    delta = joined - pool_mean
    projected = delta @ basis

    total_energy = delta.square().sum().clamp_min(1e-12)
    retained_energy = projected.square().sum().clamp_min(1e-12)

    # Split the full PCA basis according to the original view concatenation.
    # Each head gets only its corresponding 768-dimensional input block.
    projected_parts = {}
    offset = 0

    for name in names:
        component = weighted_views[name]
        dim = component.shape[1]

        basis_block = basis[offset:offset + dim, :]
        mean_block = pool_mean[:, offset:offset + dim]

        if basis_block.shape[0] != dim:
            raise ValueError(f"Invalid PCA basis block for {name}")

        # Include the corresponding block of the global concatenated PCA mean.
        centered_component = component - mean_block

        projected_parts[name] = centered_component @ basis_block
        offset += dim

    if offset != joined.shape[1]:
        raise RuntimeError("PCA view offsets do not cover the full concatenated feature")

    # Verify that the sum of per-head projections reconstructs the full projection.
    reconstructed = torch.zeros_like(projected)

    for part in projected_parts.values():
        reconstructed += part

    if not torch.allclose(reconstructed, projected, atol=1e-4, rtol=1e-4):
        raise RuntimeError(
            "Per-head PCA projections do not reconstruct the global projection"
        )

    # Additive contribution: each head's inner product with the total projection.
    # Contributions sum to 1, but individual values can be negative.
    signed_contributions = {
        name: float((part * projected).sum() / retained_energy)
        for name, part in projected_parts.items()
    }

    # Positive isolated energy shares: normalized independently across heads.
    # These do not account for cross-head interaction terms.
    isolated_energies = {
        name: part.square().sum()
        for name, part in projected_parts.items()
    }

    isolated_total = torch.stack(list(isolated_energies.values())).sum().clamp_min(1e-12)

    isolated_shares = {
        name: float(energy / isolated_total)
        for name, energy in isolated_energies.items()
    }
    output = {
        "experiment": manifest.get("experiment"),
        "model": str(args.model.resolve()),
        "seed": int(model.state["seed"]),
        "image_index_sha256": index_sha,
        "num_heads": len(names),
        "head_names": names,
        "head_pairwise_linear_cka": cka,
        "mean_pairwise_cka": sum(cka.values()) / max(len(cka), 1),
        "head_diversity_1_minus_mean_cka": 1.0 - sum(cka.values()) / max(len(cka), 1),
        "native_factor_pairwise_cosine": factor_similarity,
        "pooled_pca_retained_energy_ratio_on_sample": float(retained_energy / total_energy),
        "relative_head_contribution_to_projected_energy": signed_contributions,
        "relative_head_isolated_projected_energy": isolated_shares,
        "head_contribution_note": (
            "Signed contributions sum to 1 and account for cross-head interactions; "
            "negative values indicate destructive contributions. "
            "Isolated energy shares are nonnegative and sum to 1 but ignore cross terms."
        ),
        "analysis_rows": min(args.max_rows, len(train_rows)),
    }
    write_json(args.out, output)
    print(
        f"Mean head CKA={output['mean_pairwise_cka']:.4f}; "
        f"diversity={output['head_diversity_1_minus_mean_cka']:.4f}"
    )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
