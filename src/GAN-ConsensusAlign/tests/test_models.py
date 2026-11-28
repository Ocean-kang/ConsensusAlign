import torch

from gan_consensusalign.models import EncoderAdapter, ResidualLatentAdapter


def test_encoder_adapter_maps_native_dimension():
    model = EncoderAdapter(input_dim=17, latent_dim=8, hidden_dim=32)
    output = model(torch.randn(5, 17))
    assert output.shape == (5, 8)
    assert torch.isfinite(output).all()


def test_residual_adapter_starts_near_identity():
    x = torch.nn.functional.normalize(torch.randn(8, 12), dim=-1)
    model = ResidualLatentAdapter(latent_dim=12, hidden_dim=16)
    y = model(x)
    assert y.shape == x.shape
    assert torch.allclose(x, y, atol=1e-6)
