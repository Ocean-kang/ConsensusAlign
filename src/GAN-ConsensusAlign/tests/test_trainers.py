import torch
from torch.nn.functional import normalize

from gan_consensusalign.trainer import train_cross_modal_gan, train_intra_modal


def test_tiny_intra_and_cross_training():
    n = 24
    base_v = torch.randn(n, 8)
    base_t = torch.randn(n, 8)
    vision = {
        "v1": normalize(base_v @ torch.randn(8, 10), dim=-1),
        "v2": normalize(base_v @ torch.randn(8, 12), dim=-1),
    }
    text = {
        "t1": normalize(base_t @ torch.randn(8, 11), dim=-1),
        "t2": normalize(base_t @ torch.randn(8, 13), dim=-1),
    }
    device = torch.device("cpu")
    av, _ = train_intra_modal(
        vision, latent_dim=8, hidden_dim=16, batch_size=8, steps=2,
        learning_rate=1e-3, weight_decay=0.0, seed=1, device=device,
        lambda_adv=0.1, lambda_instance=1.0, lambda_geometry=1.0,
        lambda_variance=0.1, log_every=2,
    )
    at, _ = train_intra_modal(
        text, latent_dim=8, hidden_dim=16, batch_size=8, steps=2,
        learning_rate=1e-3, weight_decay=0.0, seed=2, device=device,
        lambda_adv=0.1, lambda_instance=1.0, lambda_geometry=1.0,
        lambda_variance=0.1, log_every=2,
    )
    zv = normalize(torch.stack([av[i](vision[name]) for i, name in enumerate(vision)]).mean(0), dim=-1)
    zt = normalize(torch.stack([at[i](text[name]) for i, name in enumerate(text)]).mean(0), dim=-1)
    gv, gt, _ = train_cross_modal_gan(
        zv, zt, hidden_dim=16, batch_size=8, relation_samples=8, steps=2,
        learning_rate=1e-3, weight_decay=0.0, seed=3, device=device,
        lambda_adv=1.0, lambda_geometry=1.0, lambda_identity=0.05,
        lambda_variance=0.1, log_every=2,
    )
    assert torch.isfinite(gv(zv)).all()
    assert torch.isfinite(gt(zt)).all()
