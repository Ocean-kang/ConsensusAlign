from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from consensusalign.core import ConsensusAlign, WPConfig
from consensusalign.data import fitting_data, load_features, read_manifest, read_tensor, seed_at
from consensusalign.evaluation import alignment_metrics, classification_metrics, retrieval_metrics

from .models import EncoderAdapter, ResidualLatentAdapter
from .trainer import train_cross_modal_gan, train_intra_modal
from .diagnostics import check_finite_tensor, check_feature_dict


DEFAULT_CONFIG = {
    "latent_dim": 768,
    "hidden_dim": 1024,
    "batch_size": 256,
    "intra_steps": 1000,
    "cross_steps": 1000,
    "learning_rate": 0.0001,
    "weight_decay": 0.00001,
    "relation_samples": 256,
    "transform_batch_size": 2048,
    "log_every": 100,
    "lambda_intra_adv": 0.1,
    "lambda_instance": 1.0,
    "lambda_intra_geometry": 5.0,
    "lambda_intra_variance": 0.1,
    "lambda_cross_adv": 1.0,
    "lambda_cross_geometry": 2.0,
    "lambda_cross_identity": 0.05,
    "lambda_cross_variance": 0.1,
    "wp": {
        "num_clusters": 30,
        "num_restarts": 30,
        "batch_size": 10000,
        "num_iterations": 100,
        "num_workers": 4,
        "num_threads": 4,
    },
}


def resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def merge_config(config: dict | None = None) -> dict:
    result = json.loads(json.dumps(DEFAULT_CONFIG))
    if config:
        for key, value in config.items():
            if key == "wp":
                result["wp"].update(value)
            else:
                result[key] = value
    required_positive = ("latent_dim", "hidden_dim", "batch_size", "transform_batch_size", "log_every")
    for key in required_positive:
        if int(result[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if int(result["intra_steps"]) < 1 or int(result["cross_steps"]) < 0:
        raise ValueError("intra_steps must be >=1 and cross_steps must be >=0")
    if int(result["relation_samples"]) < 1:
        raise ValueError("relation_samples must be positive")
    return result


def _state_dict_cpu(module: nn.Module) -> dict:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


@torch.inference_mode()
def _apply_intra(
    features: Mapping[str, torch.Tensor],
    adapters: nn.ModuleList,
    names: list[str],
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    result = {}
    for index, name in enumerate(names):
        x = features[name].float()
        chunks = []
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size].to(device)
            chunks.append(adapters[index](batch).cpu())
        result[name] = torch.cat(chunks, dim=0)
    return result


@torch.inference_mode()
def _apply_cross(
    features: Mapping[str, torch.Tensor],
    generator: ResidualLatentAdapter,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    result = {}
    for name, x in features.items():
        chunks = []
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size].float().to(device)
            chunks.append(generator(batch).cpu())
        result[name] = torch.cat(chunks, dim=0)
    return result


def _consensus(features: Mapping[str, torch.Tensor]) -> torch.Tensor:
    values = [F.normalize(value.float(), dim=-1) for value in features.values()]
    return F.normalize(torch.stack(values, dim=0).mean(dim=0), dim=-1)


def fit_features(
    vision: Mapping[str, torch.Tensor],
    text: Mapping[str, torch.Tensor],
    *,
    seed: int,
    output: str | Path,
    config: dict | None = None,
    device: str | torch.device = "auto",
) -> Path:
    """Fit the three GAN stages, then call the original ConsensusAlign WP bridge."""
    cfg = merge_config(config)
    device = resolve_device(device)

    # Stage 0: raw feature validation
    check_feature_dict(vision, "RAW_VISION")
    check_feature_dict(text, "RAW_TEXT")

    print("[DIAG] Raw features are finite.")

    torch.set_num_threads(4)
    if len(vision) < 2 or len(text) < 2:
        raise ValueError("GAN-ConsensusAlign needs >=2 vision and >=2 text encoders")
    if len({x.shape[0] for x in vision.values()}) != 1:
        raise ValueError("Vision encoders must share item rows and order")
    if len({x.shape[0] for x in text.values()}) != 1:
        raise ValueError("Text encoders must share item rows and order")

    vision_names, text_names = list(vision), list(text)
    adapters_v, hist_v = train_intra_modal(
        vision,
        latent_dim=cfg["latent_dim"],
        hidden_dim=cfg["hidden_dim"],
        batch_size=cfg["batch_size"],
        steps=cfg["intra_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        seed=seed + 11,
        device=device,
        lambda_adv=cfg["lambda_intra_adv"],
        lambda_instance=cfg["lambda_instance"],
        lambda_geometry=cfg["lambda_intra_geometry"],
        lambda_variance=cfg["lambda_intra_variance"],
        log_every=cfg["log_every"],
    )
    adapters_t, hist_t = train_intra_modal(
        text,
        latent_dim=cfg["latent_dim"],
        hidden_dim=cfg["hidden_dim"],
        batch_size=cfg["batch_size"],
        steps=cfg["intra_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        seed=seed + 23,
        device=device,
        lambda_adv=cfg["lambda_intra_adv"],
        lambda_instance=cfg["lambda_instance"],
        lambda_geometry=cfg["lambda_intra_geometry"],
        lambda_variance=cfg["lambda_intra_variance"],
        log_every=cfg["log_every"],
    )

    adapted_v = _apply_intra(
        vision, adapters_v, vision_names, device, cfg["transform_batch_size"]
    )
    adapted_t = _apply_intra(
        text, adapters_t, text_names, device, cfg["transform_batch_size"]
    )

    # Stage 1: intra-modal GAN outputs
    check_feature_dict(adapted_v, "INTRA_VISION")
    check_feature_dict(adapted_t, "INTRA_TEXT")

    consensus_v, consensus_t = _consensus(adapted_v), _consensus(adapted_t)

    check_finite_tensor(consensus_v, "INTRA_CONSENSUS", "vision")
    check_finite_tensor(consensus_t, "INTRA_CONSENSUS", "text")

    print("[DIAG] Intra-modal GAN outputs are finite.")

    cross_v, cross_t, hist_cross = train_cross_modal_gan(
        consensus_v,
        consensus_t,
        hidden_dim=cfg["hidden_dim"],
        batch_size=cfg["batch_size"],
        relation_samples=cfg["relation_samples"],
        steps=cfg["cross_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        seed=seed + 37,
        device=device,
        lambda_adv=cfg["lambda_cross_adv"],
        lambda_geometry=cfg["lambda_cross_geometry"],
        lambda_identity=cfg["lambda_cross_identity"],
        lambda_variance=cfg["lambda_cross_variance"],
        log_every=cfg["log_every"],
    )
    mapped_v = _apply_cross(adapted_v, cross_v, device, cfg["transform_batch_size"])
    mapped_t = _apply_cross(adapted_t, cross_t, device, cfg["transform_batch_size"])

    # Stage 2: cross-modal GAN outputs
    check_feature_dict(mapped_v, "CROSS_VISION")
    check_feature_dict(mapped_t, "CROSS_TEXT")

    print("[DIAG] Cross-modal GAN outputs are finite.")

    # The original implementation still owns pooling/PCA and the single shared WP bridge.
    wp = WPConfig(**cfg["wp"])
    # Stage 3: final WP input validation
    check_feature_dict(mapped_v, "WP_INPUT_VISION")
    check_feature_dict(mapped_t, "WP_INPUT_TEXT")

    print("[DIAG] All features finite. Starting original WP solver.")

    base = ConsensusAlign.fit(
        mapped_v,
        mapped_t,
        seed=seed,
        latent_dim=cfg["latent_dim"],
        weighted=False,
        anchors=None,
        wp=wp,
    )

    state = {
        "format_version": 1,
        "seed": int(seed),
        "config": cfg,
        "intra": {
            "vision": {
                "names": vision_names,
                "input_dims": [int(vision[name].shape[1]) for name in vision_names],
                "latent_dim": int(cfg["latent_dim"]),
                "hidden_dim": int(cfg["hidden_dim"]),
                "adapter_state": _state_dict_cpu(adapters_v),
            },
            "text": {
                "names": text_names,
                "input_dims": [int(text[name].shape[1]) for name in text_names],
                "latent_dim": int(cfg["latent_dim"]),
                "hidden_dim": int(cfg["hidden_dim"]),
                "adapter_state": _state_dict_cpu(adapters_t),
            },
        },
        "cross": {
            "vision_state": _state_dict_cpu(cross_v),
            "text_state": _state_dict_cpu(cross_t),
            "latent_dim": int(cfg["latent_dim"]),
            "hidden_dim": max(128, int(cfg["hidden_dim"]) // 2),
        },
        "consensus_state": base.state,
        "histories": {
            "vision_intra": hist_v,
            "text_intra": hist_t,
            "cross_modal": hist_cross,
        },
        "protocol": {
            "paired_image_text_anchors": 0,
            "cross_modal_training_uses_pairs": False,
            "within_modality_row_alignment_required": True,
            "bridge": "original ConsensusAlign WassersteinProcrustes",
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(output)
    history_path = output.parent / "history.json"
    history_path.write_text(json.dumps(state["histories"], indent=2) + "\n")
    return output


def fit_manifest(
    manifest_path: str | Path,
    output: str | Path,
    *,
    seed_index: int = 0,
    config: dict | None = None,
    device: str | torch.device = "auto",
) -> Path:
    manifest = read_manifest(manifest_path)
    seed = seed_at(seed_index)
    data, _, anchors = fitting_data(manifest, seed, num_pairs=0)
    if anchors is not None:
        raise RuntimeError("Strict unpaired fitting must not contain paired anchors")
    return fit_features(
        data["vision"], data["text"], seed=seed, output=output, config=config, device=device
    )


class GANConsensusAlign:
    """Inference wrapper: raw native features -> GAN adapters -> original native interface."""

    def __init__(self, state: dict, device: str | torch.device = "auto"):
        if state.get("format_version") != 1:
            raise ValueError("Unsupported GAN-ConsensusAlign checkpoint")
        self.state = state
        self.device = resolve_device(device)
        self.adapters: dict[str, nn.ModuleList] = {}
        for modality in ("vision", "text"):
            spec = state["intra"][modality]
            modules = nn.ModuleList(
                [
                    EncoderAdapter(dim, spec["latent_dim"], spec["hidden_dim"])
                    for dim in spec["input_dims"]
                ]
            )
            modules.load_state_dict(spec["adapter_state"])
            modules.to(self.device).eval()
            self.adapters[modality] = modules

        cross = state["cross"]
        self.cross_generators = nn.ModuleDict(
            {
                "vision": ResidualLatentAdapter(
                    cross["latent_dim"], cross["hidden_dim"]
                ),
                "text": ResidualLatentAdapter(
                    cross["latent_dim"], cross["hidden_dim"]
                ),
            }
        )
        self.cross_generators["vision"].load_state_dict(cross["vision_state"])
        self.cross_generators["text"].load_state_dict(cross["text_state"])
        self.cross_generators.to(self.device).eval()
        self.base = ConsensusAlign(state["consensus_state"])

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "auto"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return cls(state, device=device)

    @torch.inference_mode()
    def transform_feature(
        self,
        modality: str,
        name: str,
        features: torch.Tensor,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        if modality not in ("vision", "text"):
            raise ValueError("modality must be vision or text")
        spec = self.state["intra"][modality]
        if name not in spec["names"]:
            raise KeyError(f"Unknown {modality} encoder: {name}")
        index = spec["names"].index(name)
        if features.ndim != 2 or features.shape[1] != spec["input_dims"][index]:
            raise ValueError(
                f"{name}: expected [N,{spec['input_dims'][index]}], got {tuple(features.shape)}"
            )
        batch_size = batch_size or self.state["config"]["transform_batch_size"]
        adapter = self.adapters[modality][index]
        generator = self.cross_generators[modality]
        chunks = []
        for start in range(0, len(features), batch_size):
            x = features[start : start + batch_size].float().to(self.device)
            chunks.append(generator(adapter(x)).cpu())
        return torch.cat(chunks, dim=0)

    def interface(self, vision_name: str, text_name: str):
        return self.base.interface(vision_name, text_name)


def evaluate_manifest(
    model: GANConsensusAlign,
    manifest_path: str | Path,
    output: str | Path,
    *,
    block_size: int = 256,
) -> dict:
    manifest = read_manifest(manifest_path)
    task = manifest.get("task", "alignment")
    if task not in ("alignment", "classification", "retrieval"):
        raise ValueError("Evaluation task must be alignment, classification or retrieval")
    if task == "classification" and "labels" not in manifest:
        raise ValueError("Classification evaluation requires labels")

    images = {
        name: model.transform_feature("vision", name, load_features(spec))
        for name, spec in manifest["vision"].items()
    }
    labels = read_tensor(manifest["labels"]) if task == "classification" else None
    results = []

    for text_name, spec in manifest["text"].items():
        if task == "retrieval":
            raw = read_tensor(spec["path"]).float()
            if raw.ndim != 3 or raw.shape[1] < 1:
                raise ValueError("Retrieval text must have shape [images, captions, dimensions]")
            owners = torch.arange(len(raw)).repeat_interleave(raw.shape[1])
            raw = raw.flatten(0, 1)
            valid = torch.isfinite(raw).all(1)
            captions = F.normalize(raw[valid], dim=-1)
            owners = owners[valid]
            captions = model.transform_feature("text", text_name, captions)
        else:
            captions = model.transform_feature("text", text_name, load_features(spec))

        for vision_name, image_features in images.items():
            interface = model.interface(vision_name, text_name)
            if task == "alignment":
                metrics = alignment_metrics(
                    interface, image_features, captions, model.state["seed"], block_size
                )
            elif task == "classification":
                metrics = classification_metrics(
                    interface, image_features, captions, labels, block_size
                )
            else:
                if len(image_features) != len(read_tensor(spec["path"])):
                    raise ValueError("Retrieval needs the same image count in image and caption files")
                metrics = retrieval_metrics(
                    interface, image_features, captions, owners, block_size
                )
            results.append({"vision": vision_name, "text": text_name, **metrics})

    result = {"task": task, "results": results}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
