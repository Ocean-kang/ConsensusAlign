
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm import tqdm

from consensusalign import ConsensusAlign
from consensusalign._wp.randomness import Randomness
from consensusalign.data import load_features, read_manifest
from ovss.common import read_image_index, read_json, sha256_file, write_json
from ovss.dino_backend import DINOv2Reg

from .features import ConceptDataset, IndexedImageDataset, load_concept_cache
from .losses import balanced_sinkhorn, distillation_losses
from .models import DenseStudent
from .teacher import GlobalTeacher


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_global(path: str | None, manifest_spec: dict | None, label: str) -> torch.Tensor:
    if path:
        return load_features(path)
    if manifest_spec is None:
        raise ValueError(f"No feature path available for {label}; pass an explicit feature path")
    return load_features(manifest_spec)


def checkpoint_pools(model: ConsensusAlign, n_rows: int):
    saved = model.state.get("rows")
    if isinstance(saved, dict) and saved.get("vision") is not None and saved.get("text") is not None:
        vision_rows = torch.as_tensor(saved["vision"], dtype=torch.long).cpu()
        text_rows = torch.as_tensor(saved["text"], dtype=torch.long).cpu()
    else:
        seed = int(model.state["seed"])
        order = Randomness(seed).permutation(n_rows)
        vision_rows, text_rows = order[: n_rows // 2], order[n_rows // 2 :]
        vision_rows = torch.as_tensor(vision_rows, dtype=torch.long).cpu()
        text_rows = torch.as_tensor(text_rows, dtype=torch.long).cpu()

    if vision_rows.numel() == 0 or text_rows.numel() == 0:
        raise ValueError("Teacher checkpoint does not define non-empty unpaired pools")
    if vision_rows.min() < 0 or text_rows.min() < 0:
        raise ValueError("Negative row index in teacher checkpoint")
    if vision_rows.max() >= n_rows or text_rows.max() >= n_rows:
        raise ValueError("Teacher checkpoint row index exceeds the current feature corpus")
    overlap = set(vision_rows.tolist()).intersection(text_rows.tolist())
    if overlap:
        raise ValueError(
            f"Teacher checkpoint pools overlap ({len(overlap)} rows); strict unpaired training is blocked"
        )
    return vision_rows, text_rows


def build_loader(dataset, rows, batch_size, steps, workers, pin_memory):
    subset = Subset(dataset, rows.tolist())
    sampler = RandomSampler(
        subset,
        replacement=True,
        num_samples=int(batch_size) * int(steps),
    )
    return DataLoader(
        subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=workers > 0,
    )


def main(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "configs" / "coco_g2l.json",
    )
    config_args, _ = config_parser.parse_known_args(argv)
    config = json.loads(config_args.config.read_text(encoding="utf-8"))
    configured_train = config.get("training", {})
    configured_student = config.get("student", {})
    parser = argparse.ArgumentParser(
        description="Train a dense Student from a frozen ConsensusAlign global Teacher under strict unpaired sampling."
    )
    parser.add_argument("--config", type=Path, default=config_args.config)
    parser.add_argument("--teacher-model", required=True, type=Path)
    parser.add_argument("--train-manifest", type=Path, default=Path("configs/coco_train.json"))
    parser.add_argument("--teacher-vision-key", default="dinov2_b448_reg")
    parser.add_argument("--teacher-text-key", default="mpnet")
    parser.add_argument("--teacher-image-features", type=Path, default=None)
    parser.add_argument("--teacher-text-features", type=Path, default=None)
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--text-concepts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--head-mix", type=float, default=0.5)
    parser.add_argument("--mil-temperature", type=float, default=0.07)
    parser.add_argument("--teacher-epsilon", type=float, default=0.05)
    parser.add_argument("--student-epsilon", type=float, default=0.10)
    parser.add_argument("--sinkhorn-iters", type=int, default=50)
    parser.add_argument("--local-temperature", type=float, default=0.10)
    parser.add_argument("--min-teacher-confidence", type=float, default=0.01)
    parser.add_argument("--lambda-klot", type=float, default=1.0)
    parser.add_argument("--lambda-local", type=float, default=0.5)
    parser.add_argument("--no-attention", action="store_true")
    parser.set_defaults(
        epochs=configured_train.get("epochs", 10),
        steps_per_epoch=configured_train.get("steps_per_epoch", 500),
        batch_size=configured_train.get("batch_size", 8),
        lr=configured_train.get("learning_rate", 1e-4),
        weight_decay=configured_train.get("weight_decay", 1e-4),
        lambda_klot=configured_train.get("lambda_klot", 1.0),
        lambda_local=configured_train.get("lambda_local", 0.5),
        teacher_epsilon=configured_train.get("teacher_epsilon", 0.05),
        student_epsilon=configured_train.get("student_epsilon", 0.10),
        sinkhorn_iters=configured_train.get("sinkhorn_iterations", 50),
        min_teacher_confidence=configured_train.get("min_teacher_confidence", 0.01),
        local_temperature=configured_train.get("local_temperature", 0.10),
        hidden_dim=configured_student.get("hidden_dim", 512),
        embed_dim=configured_student.get("embed_dim", 256),
        head_mix=configured_student.get("head_mix", 0.5),
        mil_temperature=configured_student.get("mil_temperature", 0.07),
    )
    args = parser.parse_args(argv)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 2:
        raise ValueError("epochs/steps must be positive and batch_size must be >= 2")
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.train_manifest)
    if manifest.get("layout", "paired-corpus") != "paired-corpus":
        raise ValueError(
            "G2L strict-disjoint sampling currently requires a paired-corpus manifest "
            "so the checkpoint split can define disjoint image/text row pools."
        )
    teacher_model = ConsensusAlign.load(args.teacher_model)
    vision_keys = set(teacher_model.state["vision"]["factors"])
    text_keys = set(teacher_model.state["text"]["factors"])
    if args.teacher_vision_key not in vision_keys or args.teacher_text_key not in text_keys:
        raise KeyError(
            f"Teacher mapping keys mismatch. vision={sorted(vision_keys)}, text={sorted(text_keys)}"
        )

    image_spec = manifest["vision"].get(args.teacher_vision_key)
    text_spec = manifest["text"].get(args.teacher_text_key)
    image_global = load_global(
        str(args.teacher_image_features) if args.teacher_image_features else None,
        image_spec,
        "teacher image",
    )
    text_global = load_global(
        str(args.teacher_text_features) if args.teacher_text_features else None,
        text_spec,
        "teacher text",
    )
    image_rows = read_image_index(args.image_index)
    if len({str(row["image_id"]) for row in image_rows}) != len(image_rows):
        raise ValueError("image_index contains duplicate image_id values")
    concepts, concept_mask, cache_meta = load_concept_cache(args.text_concepts)
    n_rows = len(image_rows)
    if args.teacher_image_features:
        feature_meta_path = Path(str(args.teacher_image_features) + ".meta.json")
        if feature_meta_path.is_file():
            feature_meta = read_json(feature_meta_path)
            feature_index_hash = feature_meta.get("image_index_sha256")
            if feature_index_hash and feature_index_hash != sha256_file(args.image_index):
                raise ValueError(
                    "Teacher image feature metadata refers to a different image-index order"
                )
    if len(image_global) != n_rows or len(text_global) != n_rows or concepts.shape[0] != n_rows:
        raise ValueError(
            "Row-count mismatch: image-index, teacher image/text features and concept cache "
            f"must all have N={n_rows}; got {len(image_global)}, {len(text_global)}, {concepts.shape[0]}"
        )
    cache_hash = cache_meta.get("image_index_sha256")
    if cache_hash and cache_hash != sha256_file(args.image_index):
        raise ValueError("Concept cache was generated from a different image-index file/order")
    interface = teacher_model.interface(args.teacher_vision_key, args.teacher_text_key)
    if image_global.shape[1] != interface.mean_x.shape[-1]:
        raise ValueError(
            f"Teacher image feature dimension {image_global.shape[1]} does not match "
            f"mapping input dimension {interface.mean_x.shape[-1]}"
        )
    if text_global.shape[1] != interface.mean_y.shape[-1]:
        raise ValueError(
            f"Teacher text feature dimension {text_global.shape[1]} does not match "
            f"mapping input dimension {interface.mean_y.shape[-1]}"
        )
    vision_rows, text_rows = checkpoint_pools(teacher_model, n_rows)
    print(
        f"Strict unpaired pools: vision={len(vision_rows)}, text={len(text_rows)}, "
        f"intersection=0; teacher seed={teacher_model.state.get('seed')}"
    )

    image_dataset = IndexedImageDataset(
        args.image_index, args.image_root, image_global, image_size=args.image_size
    )
    text_dataset = ConceptDataset(concepts, concept_mask, text_global)
    pin_memory = device.type == "cuda"
    teacher = GlobalTeacher(
        args.teacher_model,
        args.teacher_vision_key,
        args.teacher_text_key,
        str(device),
    )
    dino = DINOv2Reg(
        str(device),
        hub_repo=args.hub_repo,
        model_name=args.model_name,
    )
    student_config = {
        "vision_dim": 768,
        "text_dim": int(concepts.shape[-1]),
        "hidden_dim": args.hidden_dim,
        "embed_dim": args.embed_dim,
        "head_mix": args.head_mix,
        "mil_temperature": args.mil_temperature,
    }
    student = DenseStudent(**student_config).to(device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    run_config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "student_config": student_config,
        "strict_unpaired": True,
        "vision_pool_size": int(len(vision_rows)),
        "text_pool_size": int(len(text_rows)),
        "pool_intersection": 0,
        "teacher_checkpoint_seed": int(teacher_model.state["seed"]),
        "image_index_sha256": sha256_file(args.image_index),
        "concept_cache_sha256": sha256_file(args.text_concepts),
    }
    (args.out / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    log_path = args.out / "train.jsonl"
    best_loss = float("inf")
    started = time.time()

    for epoch in range(args.epochs):
        image_loader = build_loader(
            image_dataset, vision_rows, args.batch_size, args.steps_per_epoch,
            args.workers, pin_memory
        )
        text_loader = build_loader(
            text_dataset, text_rows, args.batch_size, args.steps_per_epoch,
            args.workers, pin_memory
        )
        student.train()
        epoch_values = []
        progress = tqdm(zip(image_loader, text_loader), total=args.steps_per_epoch, desc=f"G2L {epoch+1}/{args.epochs}")
        for step, (image_batch, text_batch) in enumerate(progress):
            images, image_global_batch, image_ids = image_batch
            concept_batch, concept_mask_batch, text_global_batch, text_ids = text_batch
            # Runtime guard: no physical image/caption identity can enter a training pair.
            if set(image_ids.tolist()).intersection(text_ids.tolist()):
                raise RuntimeError("A sampled image row overlaps a sampled text row")

            images = images.to(device, non_blocking=True)
            concept_batch = concept_batch.to(device, dtype=torch.float32, non_blocking=True)
            concept_mask_batch = concept_mask_batch.to(device, non_blocking=True)
            image_global_batch = image_global_batch.to(device, dtype=torch.float32, non_blocking=True)
            text_global_batch = text_global_batch.to(device, dtype=torch.float32, non_blocking=True)

            # DINO is frozen. Clone inference tensors before passing them to trainable projectors.
            patches, attention = dino.encode(images, need_attention=not args.no_attention)
            patches = patches.detach().clone()
            if attention is not None:
                attention = attention.detach().clone()

            with torch.no_grad():
                teacher_scores = teacher.similarity(image_global_batch, text_global_batch)
                teacher_plan = balanced_sinkhorn(
                    teacher_scores,
                    epsilon=args.teacher_epsilon,
                    iterations=args.sinkhorn_iters,
                )

            student_scores = student.local_similarity(
                patches,
                attention,
                concept_batch,
                concept_mask_batch,
            )
            student_plan = balanced_sinkhorn(
                student_scores,
                epsilon=args.student_epsilon,
                iterations=args.sinkhorn_iters,
            )
            losses = distillation_losses(
                teacher_plan,
                student_plan,
                student_scores,
                min_confidence=args.min_teacher_confidence,
                local_temperature=args.local_temperature,
            )
            total = args.lambda_klot * losses["klot"] + args.lambda_local * losses["local"]

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            optimizer.step()

            values = {
                "loss": float(total.detach()),
                "klot": float(losses["klot"].detach()),
                "local": float(losses["local"].detach()),
                "teacher_confidence": float(losses["teacher_confidence"].detach()),
                "confident_row_fraction": float(losses["confident_row_fraction"].detach()),
                "confident_col_fraction": float(losses["confident_col_fraction"].detach()),
            }
            epoch_values.append(values)
            progress.set_postfix(loss=f"{values['loss']:.4f}", klot=f"{values['klot']:.4f}")

        summary = {
            "epoch": epoch + 1,
            **{
                key: float(np.mean([row[key] for row in epoch_values]))
                for key in epoch_values[0]
            },
            "elapsed_seconds": time.time() - started,
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(json.dumps(summary, ensure_ascii=False))

        payload = {
            "format_version": 1,
            "model_state": student.state_dict(),
            "model_config": student_config,
            "epoch": epoch + 1,
            "metrics": summary,
            "run_config": run_config,
        }
        temporary = args.out / ".last.tmp.pt"
        torch.save(payload, temporary)
        temporary.replace(args.out / "last.pt")
        if summary["loss"] < best_loss:
            best_loss = summary["loss"]
            temporary = args.out / ".best.tmp.pt"
            torch.save(payload, temporary)
            temporary.replace(args.out / "best.pt")

    write_json(
        args.out / "summary.json",
        {
            "best_train_loss": best_loss,
            "epochs": args.epochs,
            "strict_unpaired": True,
            "vision_pool_size": int(len(vision_rows)),
            "text_pool_size": int(len(text_rows)),
            "pool_intersection": 0,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(f"Training complete. Best checkpoint: {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
