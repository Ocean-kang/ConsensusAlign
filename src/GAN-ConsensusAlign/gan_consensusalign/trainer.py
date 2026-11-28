from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .losses import (
    geometry_preservation,
    identity_regularizer,
    instance_consistency,
    relation_descriptors,
    uniform_confusion_loss,
    variance_floor_loss,
)
from .models import DomainDiscriminator, EncoderAdapter, RelationDiscriminator, ResidualLatentAdapter
from .diagnostics import (
    check_finite_tensor,
    check_module_gradients,
    check_module_parameters,
)


def _sample_indices(n: int, batch_size: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(n, (batch_size,), generator=generator)


def _freeze(module: nn.Module, frozen: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(not frozen)


def train_intra_modal(
    features: Mapping[str, torch.Tensor],
    *,
    latent_dim: int,
    hidden_dim: int,
    batch_size: int,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    lambda_adv: float,
    lambda_instance: float,
    lambda_geometry: float,
    lambda_variance: float,
    log_every: int = 100,
) -> tuple[nn.ModuleList, list[dict]]:
    """Train one independent multi-encoder adversarial system for one modality.

    The row order is assumed to be identical across encoders of this modality.
    """
    names = list(features)
    if len(names) < 2:
        raise ValueError("Intra-modal GAN requires at least two encoders")
    row_counts = {int(features[name].shape[0]) for name in names}
    if len(row_counts) != 1:
        raise ValueError("All encoders within a modality must have identical row counts")
    n = row_counts.pop()
    if n < 3 or batch_size < 3:
        raise ValueError("Intra-modal training needs at least three rows per sampled batch")
    if steps < 1:
        raise ValueError("intra-modal steps must be >= 1")

    torch.manual_seed(seed)
    adapters = nn.ModuleList(
        [EncoderAdapter(features[name].shape[1], latent_dim, hidden_dim) for name in names]
    ).to(device)
    discriminator = DomainDiscriminator(
        latent_dim, len(names), hidden_dim=max(128, hidden_dim // 2)
    ).to(device)
    opt_g = torch.optim.AdamW(adapters.parameters(), lr=learning_rate, weight_decay=weight_decay)
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(seed + 17)
    history: list[dict] = []

    for step in range(1, steps + 1):
        indices = _sample_indices(n, batch_size, generator)
        batch = [features[name][indices].detach().to(device=device, dtype=torch.float32) for name in names]

        for name, x in zip(names, batch):
            check_finite_tensor(x, "INTRA_INPUT", name, step)

        # Discriminator update: identify the source encoder.
        if lambda_adv > 0:
            with torch.no_grad():
                detached = [adapters[i](x) for i, x in enumerate(batch)]

            for name, z in zip(names, detached):
                check_finite_tensor(z, "INTRA_ADAPTER_D", name, step)

            logits_d = discriminator(torch.cat(detached, dim=0))
            check_finite_tensor(logits_d, "INTRA_DISCRIMINATOR", "logits", step)
            labels = torch.cat(
                [torch.full((batch_size,), i, dtype=torch.long, device=device) for i in range(len(names))]
            )
            d_loss = F.cross_entropy(logits_d, labels)
            check_finite_tensor(d_loss, "INTRA_D_LOSS", step=step)

            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()

            check_module_gradients(discriminator, "INTRA_D_GRAD", step)

            grad_norm = nn.utils.clip_grad_norm_(
                discriminator.parameters(), 5.0, error_if_nonfinite=True
            )
            check_finite_tensor(grad_norm, "INTRA_D_CLIP", step=step)

            opt_d.step()
            check_module_parameters(discriminator, "INTRA_D_PARAM", step)

            d_acc = (logits_d.argmax(dim=-1) == labels).float().mean().detach()
        else:
            d_loss = torch.zeros((), device=device)
            d_acc = torch.zeros((), device=device)

        # Generator/adapters update: remove encoder identity without erasing item/geometry structure.
        _freeze(discriminator, True)
        mapped = [adapters[i](x) for i, x in enumerate(batch)]

        for name, z in zip(names, mapped):
            check_finite_tensor(z, "INTRA_GENERATOR", name, step)

        if lambda_adv > 0:
            logits_g = discriminator(torch.cat(mapped, dim=0))
            check_finite_tensor(logits_g, "INTRA_G_LOGITS", step=step)
            adv_loss = uniform_confusion_loss(logits_g)
        else:
            adv_loss = torch.zeros((), device=device)

        inst_loss = instance_consistency(mapped) if lambda_instance > 0 else torch.zeros((), device=device)
        geom_terms = [
            geometry_preservation(x, z) for x, z in zip(batch, mapped)
        ] if lambda_geometry > 0 else []
        geom_loss = torch.stack(geom_terms).mean() if geom_terms else torch.zeros((), device=device)
        var_terms = [
            variance_floor_loss(x, z) for x, z in zip(batch, mapped)
        ] if lambda_variance > 0 else []
        var_loss = torch.stack(var_terms).mean() if var_terms else torch.zeros((), device=device)

        g_loss = (
            lambda_adv * adv_loss
            + lambda_instance * inst_loss
            + lambda_geometry * geom_loss
            + lambda_variance * var_loss
        )

        check_finite_tensor(g_loss, "INTRA_G_LOSS", step=step)

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()

        check_module_gradients(adapters, "INTRA_G_GRAD", step)

        grad_norm = nn.utils.clip_grad_norm_(
            adapters.parameters(), 5.0, error_if_nonfinite=True
        )
        check_finite_tensor(grad_norm, "INTRA_G_CLIP", step=step)

        opt_g.step()
        check_module_parameters(adapters, "INTRA_G_PARAM", step)
        _freeze(discriminator, False)

        if step % log_every == 0 or step == 1 or step == steps:
            record = {
                    "step": step,
                    "d_loss": float(d_loss.detach().cpu()),
                    "d_accuracy": float(d_acc.cpu()),
                    "g_loss": float(g_loss.detach().cpu()),
                    "adv": float(adv_loss.detach().cpu()),
                    "instance": float(inst_loss.detach().cpu()),
                    "geometry": float(geom_loss.detach().cpu()),
                    "variance": float(var_loss.detach().cpu()),
                }
            history.append(record)
            print(
                f"[intra] step={step}/{steps} d={record['d_loss']:.4f} "
                f"d_acc={record['d_accuracy']:.3f} g={record['g_loss']:.4f}"
            )

    adapters.eval()
    return adapters, history


def train_cross_modal_gan(
    vision_consensus: torch.Tensor,
    text_consensus: torch.Tensor,
    *,
    hidden_dim: int,
    batch_size: int,
    relation_samples: int,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    lambda_adv: float,
    lambda_geometry: float,
    lambda_identity: float,
    lambda_variance: float,
    log_every: int = 100,
) -> tuple[ResidualLatentAdapter, ResidualLatentAdapter, list[dict]]:
    """Adversarially harmonize pair/triplet geometry distributions across modalities.

    This stage does not create image-text pairs. The discriminator only sees
    within-modality relational descriptors sampled independently in each domain.
    """
    if vision_consensus.ndim != 2 or text_consensus.ndim != 2:
        raise ValueError("Consensus features must be two-dimensional")
    if vision_consensus.shape[1] != text_consensus.shape[1]:
        raise ValueError("Vision and text consensus spaces must have the same latent dimension")
    if min(len(vision_consensus), len(text_consensus), batch_size) < 3:
        raise ValueError("Cross-modal relation GAN needs at least three rows per domain")

    # The intra-modal adapters are frozen at this stage. Detach their outputs so
    # the cross-modal optimizer cannot backpropagate into (or retain) their graphs.
    vision_consensus = vision_consensus.detach().float().cpu()
    text_consensus = text_consensus.detach().float().cpu()
    latent_dim = vision_consensus.shape[1]
    torch.manual_seed(seed)
    gen_v = ResidualLatentAdapter(latent_dim, hidden_dim=max(128, hidden_dim // 2)).to(device)
    gen_t = ResidualLatentAdapter(latent_dim, hidden_dim=max(128, hidden_dim // 2)).to(device)
    discriminator = RelationDiscriminator(descriptor_dim=5, hidden_dim=128).to(device)
    opt_g = torch.optim.AdamW(
        list(gen_v.parameters()) + list(gen_t.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rng = torch.Generator(device="cpu").manual_seed(seed + 101)
    history: list[dict] = []

    if steps == 0:
        gen_v.eval()
        gen_t.eval()
        return gen_v, gen_t, history
    if steps < 0:
        raise ValueError("cross-modal steps must be >= 0")

    nv, nt = len(vision_consensus), len(text_consensus)
    for step in range(1, steps + 1):
        iv = _sample_indices(nv, batch_size, rng)
        it = _sample_indices(nt, batch_size, rng)
        xv = vision_consensus[iv].to(device=device, dtype=torch.float32)
        xt = text_consensus[it].to(device=device, dtype=torch.float32)

        check_finite_tensor(xv, "CROSS_INPUT", "vision", step)
        check_finite_tensor(xt, "CROSS_INPUT", "text", step)

        # Discriminator update: classify modality from relation statistics, not raw embeddings.
        if lambda_adv > 0:
            with torch.no_grad():
                rv = relation_descriptors(gen_v(xv), relation_samples)
                rt = relation_descriptors(gen_t(xt), relation_samples)

            check_finite_tensor(rv, "CROSS_RELATION_D", "vision", step)
            check_finite_tensor(rt, "CROSS_RELATION_D", "text", step)

            relation_batch = torch.cat([rv, rt], dim=0)
            labels = torch.cat(
                [
                    torch.zeros(len(rv), dtype=torch.long, device=device),
                    torch.ones(len(rt), dtype=torch.long, device=device),
                ]
            )
            logits_d = discriminator(relation_batch)
            check_finite_tensor(logits_d, "CROSS_D_LOGITS", step=step)

            d_loss = F.cross_entropy(logits_d, labels)
            check_finite_tensor(d_loss, "CROSS_D_LOSS", step=step)

            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()

            check_module_gradients(discriminator, "CROSS_D_GRAD", step)

            grad_norm = nn.utils.clip_grad_norm_(
                discriminator.parameters(), 5.0, error_if_nonfinite=True
            )
            check_finite_tensor(grad_norm, "CROSS_D_CLIP", step=step)

            opt_d.step()
            check_module_parameters(discriminator, "CROSS_D_PARAM", step)

            d_acc = (logits_d.argmax(dim=-1) == labels).float().mean().detach()
        else:
            d_loss = torch.zeros((), device=device)
            d_acc = torch.zeros((), device=device)

        _freeze(discriminator, True)
        mapped_v, mapped_t = gen_v(xv), gen_t(xt)

        check_finite_tensor(mapped_v, "CROSS_GENERATOR", "vision", step)
        check_finite_tensor(mapped_t, "CROSS_GENERATOR", "text", step)

        if lambda_adv > 0:
            rv = relation_descriptors(mapped_v, relation_samples)
            rt = relation_descriptors(mapped_t, relation_samples)
            check_finite_tensor(rv, "CROSS_RELATION_G", "vision", step)
            check_finite_tensor(rt, "CROSS_RELATION_G", "text", step)

            logits_g = discriminator(torch.cat([rv, rt], dim=0))
            check_finite_tensor(logits_g, "CROSS_G_LOGITS", step=step)
            adv_loss = uniform_confusion_loss(logits_g)
        else:
            adv_loss = torch.zeros((), device=device)

        geom_loss = (
            geometry_preservation(xv, mapped_v) + geometry_preservation(xt, mapped_t)
            if lambda_geometry > 0 else torch.zeros((), device=device)
        )
        identity_loss = (
            identity_regularizer(xv, mapped_v) + identity_regularizer(xt, mapped_t)
            if lambda_identity > 0 else torch.zeros((), device=device)
        )
        variance_loss = (
            variance_floor_loss(xv, mapped_v) + variance_floor_loss(xt, mapped_t)
            if lambda_variance > 0 else torch.zeros((), device=device)
        )
        g_loss = (
            lambda_adv * adv_loss
            + lambda_geometry * geom_loss
            + lambda_identity * identity_loss
            + lambda_variance * variance_loss
        )

        check_finite_tensor(g_loss, "CROSS_G_LOSS", step=step)

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()

        check_module_gradients(gen_v, "CROSS_G_V_GRAD", step)
        check_module_gradients(gen_t, "CROSS_G_T_GRAD", step)

        grad_norm = nn.utils.clip_grad_norm_(
            list(gen_v.parameters()) + list(gen_t.parameters()),
            5.0,
            error_if_nonfinite=True
        )
        check_finite_tensor(grad_norm, "CROSS_G_CLIP", step=step)

        opt_g.step()

        check_module_parameters(gen_v, "CROSS_G_V_PARAM", step)
        check_module_parameters(gen_t, "CROSS_G_T_PARAM", step)
        _freeze(discriminator, False)

        if step % log_every == 0 or step == 1 or step == steps:
            record = {
                    "step": step,
                    "d_loss": float(d_loss.detach().cpu()),
                    "d_accuracy": float(d_acc.cpu()),
                    "g_loss": float(g_loss.detach().cpu()),
                    "adv": float(adv_loss.detach().cpu()),
                    "geometry": float(geom_loss.detach().cpu()),
                    "identity": float(identity_loss.detach().cpu()),
                    "variance": float(variance_loss.detach().cpu()),
                }
            history.append(record)
            print(
                f"[cross] step={step}/{steps} d={record['d_loss']:.4f} "
                f"d_acc={record['d_accuracy']:.3f} g={record['g_loss']:.4f}"
            )

    gen_v.eval()
    gen_t.eval()
    return gen_v, gen_t, history
