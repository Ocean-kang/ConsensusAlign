from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from consensusalign.data import seed_at

from .pipeline import DEFAULT_CONFIG, GANConsensusAlign, evaluate_manifest, fit_manifest, fit_features


def _config(path: Path | None) -> dict:
    if path is None:
        return DEFAULT_CONFIG
    return json.loads(path.read_text())


def _device(value: str) -> str:
    return value


def _run_smoke(device: str) -> dict:
    from torch.nn.functional import normalize

    n = 64
    generator = torch.Generator().manual_seed(123)
    base_v = torch.randn(n, 12, generator=generator)
    base_t = torch.randn(n, 12, generator=generator)
    vision = {
        "vision_a": normalize(base_v @ torch.randn(12, 16, generator=generator), dim=-1),
        "vision_b": normalize(base_v @ torch.randn(12, 20, generator=generator), dim=-1),
        "vision_c": normalize(base_v @ torch.randn(12, 24, generator=generator), dim=-1),
    }
    text = {
        "text_a": normalize(base_t @ torch.randn(12, 18, generator=generator), dim=-1),
        "text_b": normalize(base_t @ torch.randn(12, 22, generator=generator), dim=-1),
    }
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg.update(
        latent_dim=8,
        hidden_dim=32,
        batch_size=16,
        intra_steps=2,
        cross_steps=2,
        relation_samples=16,
        transform_batch_size=32,
        log_every=1,
        wp={
            "num_clusters": 3,
            "num_restarts": 1,
            "batch_size": 16,
            "num_iterations": 1,
            "num_workers": 1,
            "num_threads": 1,
        },
    )
    import tempfile

    with tempfile.TemporaryDirectory(prefix="gan_consensusalign_smoke_") as temp:
        checkpoint = Path(temp) / "model.pt"
        fit_features(vision, text, seed=123, output=checkpoint, config=cfg, device=device)
        model = GANConsensusAlign.load(checkpoint, device=device)
        v = model.transform_feature("vision", "vision_a", vision["vision_a"])
        t = model.transform_feature("text", "text_a", text["text_a"])
        scores = model.interface("vision_a", "text_a").similarity(v[:4], t)
        return {
            "status": "ok",
            "checkpoint_roundtrip": True,
            "similarity_shape": list(scores.shape),
            "finite": bool(torch.isfinite(scores).all()),
            "note": "Synthetic software smoke only; not a research result.",
        }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="GAN-ConsensusAlign research extension")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="train intra-modal GANs, cross-modal relation GAN, then WP bridge")
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--seed-index", type=int, default=0, choices=range(5))
    fit.add_argument("--config", type=Path, default=None)
    fit.add_argument("--device", type=_device, default="auto")
    fit.add_argument("--intra-steps", type=int, default=None)
    fit.add_argument("--cross-steps", type=int, default=None)
    fit.add_argument("--batch-size", type=int, default=None)
    fit.add_argument("--latent-dim", type=int, default=None)
    fit.add_argument("--wp-iterations", type=int, default=None)

    evaluate = sub.add_parser("evaluate", help="evaluate a GAN-ConsensusAlign checkpoint")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", type=_device, default="auto")
    evaluate.add_argument("--block-size", type=int, default=256)

    smoke = sub.add_parser("smoke", help="run a tiny synthetic end-to-end software check")
    smoke.add_argument("--device", type=_device, default="cpu")

    args = parser.parse_args(argv)
    torch.set_num_threads(4)

    if args.command == "fit":
        cfg = _config(args.config)
        for key in ("intra_steps", "cross_steps", "batch_size", "latent_dim"):
            value = getattr(args, key)
            if value is not None:
                cfg[key] = value
        if args.wp_iterations is not None:
            cfg.setdefault("wp", {})["num_iterations"] = args.wp_iterations
        seed = seed_at(args.seed_index)
        path = fit_manifest(
            args.manifest, args.output, seed_index=args.seed_index, config=cfg, device=args.device
        )
        print(json.dumps({"checkpoint": str(path), "seed_index": args.seed_index, "seed": seed}, indent=2))
    elif args.command == "evaluate":
        model = GANConsensusAlign.load(args.model, device=args.device)
        result = evaluate_manifest(model, args.manifest, args.output, block_size=args.block_size)
        print(json.dumps({"output": str(args.output), "task": result["task"], "n_results": len(result["results"])}, indent=2))
    else:
        print(json.dumps(_run_smoke(args.device), indent=2))


if __name__ == "__main__":
    main()
