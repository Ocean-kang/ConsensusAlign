import torch
from torch.nn import functional as F

from gan_consensusalign.losses import (
    geometry_preservation,
    relation_descriptors,
    uniform_confusion_loss,
)


def test_geometry_preservation_is_zero_for_identity():
    x = F.normalize(torch.randn(16, 12), dim=-1)
    loss = geometry_preservation(x, x)
    assert torch.isfinite(loss)
    assert loss.item() < 1e-7


def test_relation_descriptor_shape_and_finiteness():
    x = F.normalize(torch.randn(32, 12), dim=-1)
    relations = relation_descriptors(x, count=64)
    assert relations.shape == (64, 5)
    assert torch.isfinite(relations).all()


def test_uniform_confusion_loss_is_finite():
    logits = torch.randn(24, 3, requires_grad=True)
    loss = uniform_confusion_loss(logits)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
