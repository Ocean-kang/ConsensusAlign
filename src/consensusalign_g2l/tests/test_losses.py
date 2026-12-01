
import torch

from consensusalign_g2l.losses import balanced_sinkhorn, distillation_losses


def test_sinkhorn_uniform_marginals():
    scores = torch.randn(8, 8, requires_grad=True)
    plan = balanced_sinkhorn(scores, epsilon=0.2, iterations=80)
    assert torch.allclose(plan.sum(1), torch.full((8,), 1 / 8), atol=2e-3)
    assert torch.allclose(plan.sum(0), torch.full((8,), 1 / 8), atol=2e-3)
    plan.square().sum().backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()


def test_distillation_loss_has_finite_gradients():
    teacher_scores = torch.randn(4, 4)
    student_scores = torch.randn(4, 4, requires_grad=True)
    teacher_plan = balanced_sinkhorn(teacher_scores, epsilon=0.2)
    student_plan = balanced_sinkhorn(student_scores, epsilon=0.2)
    losses = distillation_losses(teacher_plan, student_plan, student_scores)
    total = losses["klot"] + 0.5 * losses["local"]
    total.backward()
    assert torch.isfinite(total)
    assert student_scores.grad is not None
    assert torch.isfinite(student_scores.grad).all()
