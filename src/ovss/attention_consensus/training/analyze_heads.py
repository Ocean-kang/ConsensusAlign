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
    # Reconstruct the exact pooled input geometry to estimate retained PCA energy.
    joined = torch.cat(
        [pool["weights"][name] * centered[name] / len(names) ** 0.5 for name in names],
        dim=1,
    )
    delta = joined - pool["mean"]
    projected = delta @ pool["basis"]
    total_energy = delta.square().sum().clamp_min(1e-12)
    retained_energy = projected.square().sum()
    contributions = {}
    for name in names:
        component = pool["weights"][name] * centered[name] / len(names) ** 0.5
        contributions[name] = float((component @ pool["basis"]).square().sum() / retained_energy.clamp_min(1e-12))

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
        "relative_head_contribution_to_projected_energy": contributions,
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
