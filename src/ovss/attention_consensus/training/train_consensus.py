from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from consensusalign.core import ConsensusAlign, WPConfig
from consensusalign.data import fitting_data, read_manifest, seed_at

from ..common import atomic_torch_save, make_unpaired_split, validate_manifest_identity, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fit original ConsensusAlign on attention-head views with hard-coded num_pairs=0."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output model.pt path")
    parser.add_argument("--seed-index", type=int, default=0, choices=range(5))
    parser.add_argument("--latent-dim", type=int, default=768)
    parser.add_argument("--weighting", choices=["uniform", "agreement"], default="uniform")
    parser.add_argument("--clusters", type=int, default=30)
    parser.add_argument("--restarts", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = args.manifest.resolve()
    manifest = read_manifest(manifest_path)
    rows, index_sha = validate_manifest_identity(manifest_path, manifest)
    seed = seed_at(args.seed_index)
    expected_v, expected_t, split_report = make_unpaired_split(
        [str(row["image_id"]) for row in rows], seed
    )
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite or choose a new output path")

    torch.set_num_threads(args.threads)
    data, split_rows, anchors = fitting_data(manifest, seed, num_pairs=0)
    if anchors is not None:
        raise RuntimeError("fitting_data unexpectedly returned anchors despite num_pairs=0")
    if not torch.equal(split_rows["vision"], expected_v) or not torch.equal(split_rows["text"], expected_t):
        raise RuntimeError("Local split differs from consensusalign.data.fitting_data; aborting")
    if set(split_rows["vision"].tolist()).intersection(split_rows["text"].tolist()):
        raise RuntimeError("Vision/text row indices overlap; refusing to fit")

    wp = WPConfig(
        num_clusters=args.clusters,
        num_restarts=args.restarts,
        batch_size=args.batch_size,
        num_iterations=args.iterations,
        num_workers=args.workers,
        num_threads=args.threads,
    )
    started = time.perf_counter()
    model = ConsensusAlign.fit(
        data["vision"],
        data["text"],
        seed=seed,
        latent_dim=args.latent_dim,
        weighted=args.weighting == "agreement",
        anchors=None,
        wp=wp,
    )
    fit_seconds = time.perf_counter() - started

    model.state["rows"] = split_rows
    model.state["run_identity"] = hashlib.sha256(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "image_index_sha256": index_sha,
                "seed": seed,
                "num_pairs": 0,
                "latent_dim": args.latent_dim,
                "weighting": args.weighting,
                "wp": asdict(wp),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    model.state["experiment_meta"] = {
        "experiment": manifest.get("experiment"),
        "manifest": str(manifest_path),
        "image_index_sha256": index_sha,
        "strict_unpaired": True,
        "num_pairs": 0,
        "anchors": None,
        "split": split_report,
    }

    output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output)

    config_record = {
        "experiment": manifest.get("experiment"),
        "manifest": str(manifest_path),
        "image_index_sha256": index_sha,
        "seed_index": args.seed_index,
        "seed": seed,
        "num_pairs": 0,
        "latent_dim": args.latent_dim,
        "weighting": args.weighting,
        "wp": asdict(wp),
        "vision_views": list(manifest["vision"]),
        "text_views": list(manifest["text"]),
        "strict_unpaired": True,
    }
    write_json(output_dir / "config.json", config_record)

    # The upstream WP API returns its fitted bridge but does not expose an
    # iteration trace. Keep an honest stage-level history instead of inventing
    # per-iteration losses.
    write_json(
        output_dir / "history.json",
        {
            "history_scope": "stage-level events; upstream ConsensusAlign/WP exposes no iteration trace",
            "events": [
                {"stage": "feature_loading_and_unpaired_split", "status": "complete"},
                {
                    "stage": "consensusalign_fit",
                    "status": "complete",
                    "elapsed_seconds": fit_seconds,
                    "anchors": 0,
                    "num_pairs": 0,
                },
                {"stage": "native_mapping_export", "status": "complete"},
            ],
        },
    )

    native_dir = output_dir / "native_mappings"
    native_dir.mkdir(parents=True, exist_ok=True)
    mapping_rows = []
    for vision_name in manifest["vision"]:
        for text_name in manifest["text"]:
            interface = model.interface(vision_name, text_name)
            mapping_path = native_dir / f"{vision_name}__{text_name}.pt"
            atomic_torch_save(
                {
                    "mean_x": interface.mean_x.cpu(),
                    "mean_y": interface.mean_y.cpu(),
                    "weight": interface.weight.cpu(),
                    "vision": vision_name,
                    "text": text_name,
                    "seed": seed,
                },
                mapping_path,
            )
            mapping_rows.append(
                {
                    "vision": vision_name,
                    "text": text_name,
                    "path": str(mapping_path.resolve()),
                }
            )
    write_json(output_dir / "native_mappings" / "index.json", {"mappings": mapping_rows})

    run_record = {
        "status": "complete",
        "experiment": manifest.get("experiment"),
        "model": str(args.output.resolve()),
        "seed_index": args.seed_index,
        "seed": seed,
        "num_pairs": 0,
        "anchors": 0,
        "strict_unpaired": True,
        "split": split_report,
        "vision_views": list(manifest["vision"]),
        "text_views": list(manifest["text"]),
        "latent_dim": args.latent_dim,
        "weighting": args.weighting,
        "wp": asdict(wp),
        "fit_seconds": fit_seconds,
        "manifest": str(manifest_path),
        "image_index_sha256": index_sha,
    }
    write_json(output_dir / "run.json", run_record)
    print(
        f"Fitted {manifest.get('experiment')} | seed={seed} | "
        f"vision={split_report['vision_train_images']} | text={split_report['text_train_images']} | "
        f"overlap=0 | num_pairs=0 | {fit_seconds:.1f}s"
    )
    print(f"Saved model: {args.output}")


if __name__ == "__main__":
    main()
