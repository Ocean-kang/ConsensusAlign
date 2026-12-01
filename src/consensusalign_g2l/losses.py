
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def balanced_sinkhorn(
    scores: torch.Tensor,
    epsilon: float = 0.05,
    iterations: int = 50,
) -> torch.Tensor:
    """Balanced entropic OT plan with uniform marginals; differentiable in scores."""
    if scores.ndim != 2 or min(scores.shape) < 1:
        raise ValueError(f"Expected a non-empty matrix, got {tuple(scores.shape)}")
    if epsilon <= 0 or iterations < 1:
        raise ValueError("epsilon and iterations must be positive")
    scores = scores.float()
    n, m = scores.shape
    log_kernel = scores / float(epsilon)
    log_a = scores.new_full((n,), -math.log(n))
    log_b = scores.new_full((m,), -math.log(m))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(iterations):
        log_u = log_a - torch.logsumexp(log_kernel + log_v.unsqueeze(0), dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u.unsqueeze(1), dim=0)
    log_plan = log_kernel + log_u.unsqueeze(1) + log_v.unsqueeze(0)
    plan = torch.exp(log_plan)
    return plan / plan.sum().clamp_min(1e-12)


def _row_distribution(plan: torch.Tensor) -> torch.Tensor:
    return plan / plan.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _column_distribution(plan: torch.Tensor) -> torch.Tensor:
    return plan / plan.sum(dim=0, keepdim=True).clamp_min(1e-12)


def _confidence(distribution: torch.Tensor, dim: int) -> torch.Tensor:
    count = distribution.shape[dim]
    if count <= 1:
        return distribution.new_ones(distribution.shape[1 - dim])
    entropy = -(distribution * distribution.clamp_min(1e-12).log()).sum(dim=dim)
    return (1.0 - entropy / math.log(count)).clamp(0.0, 1.0)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(values.dtype)
    if weights.sum().detach().item() <= 1e-8:
        weights = torch.ones_like(weights)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def distillation_losses(
    teacher_plan: torch.Tensor,
    student_plan: torch.Tensor,
    student_scores: torch.Tensor,
    min_confidence: float = 0.01,
    local_temperature: float = 0.10,
) -> dict[str, torch.Tensor]:
    """Bidirectional confidence-weighted OT KL and pre-OT local relation CE."""
    teacher_plan = teacher_plan.detach()
    t_row = _row_distribution(teacher_plan)
    s_row = _row_distribution(student_plan)
    t_col = _column_distribution(teacher_plan)
    s_col = _column_distribution(student_plan)

    row_conf = _confidence(t_row, dim=1)
    col_conf = _confidence(t_col, dim=0)
    row_weight = row_conf * (row_conf >= float(min_confidence)).to(row_conf.dtype)
    col_weight = col_conf * (col_conf >= float(min_confidence)).to(col_conf.dtype)

    row_kl = (
        t_row * (t_row.clamp_min(1e-12).log() - s_row.clamp_min(1e-12).log())
    ).sum(dim=1)
    col_kl = (
        t_col * (t_col.clamp_min(1e-12).log() - s_col.clamp_min(1e-12).log())
    ).sum(dim=0)
    klot = 0.5 * (_weighted_mean(row_kl, row_weight) + _weighted_mean(col_kl, col_weight))

    row_ce = -(t_row * F.log_softmax(student_scores / local_temperature, dim=1)).sum(dim=1)
    col_ce = -(t_col * F.log_softmax(student_scores / local_temperature, dim=0)).sum(dim=0)
    local = 0.5 * (_weighted_mean(row_ce, row_weight) + _weighted_mean(col_ce, col_weight))

    return {
        "klot": klot,
        "local": local,
        "teacher_confidence": 0.5 * (row_conf.mean() + col_conf.mean()),
        "confident_row_fraction": (row_conf >= float(min_confidence)).float().mean(),
        "confident_col_fraction": (col_conf >= float(min_confidence)).float().mean(),
    }
