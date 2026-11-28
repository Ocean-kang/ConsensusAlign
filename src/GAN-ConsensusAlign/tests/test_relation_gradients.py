import torch
from torch.nn import functional as F

import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from gan_consensusalign.losses import relation_descriptors
from gan_consensusalign.models import ResidualLatentAdapter


def test_identical_embeddings_have_finite_gradients():
    base = F.normalize(torch.randn(1, 16), dim=-1)
    x = base.repeat(8, 1).clone().requires_grad_(True)

    relations = relation_descriptors(x, count=64)
    loss = relations.square().mean()

    loss.backward()

    assert torch.isfinite(relations).all()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_text_generator_has_finite_gradients():
    base = F.normalize(torch.randn(1, 16), dim=-1)
    x = base.repeat(8, 1)

    generator = ResidualLatentAdapter(16, hidden_dim=8)

    # Use nonzero residual weights to exercise the generator gradient.
    with torch.no_grad():
        generator.net[-1].weight.normal_(0, 0.01)
        generator.net[-1].bias.normal_(0, 0.01)

    z = generator(x)
    relations = relation_descriptors(z, count=64)
    loss = relations.square().mean()

    loss.backward()

    for name, parameter in generator.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
