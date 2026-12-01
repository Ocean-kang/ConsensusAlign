
import torch

from consensusalign_g2l.models import DenseStudent


def test_local_similarity_shape_and_gradient():
    model = DenseStudent(vision_dim=32, text_dim=24, hidden_dim=16, embed_dim=12)
    patches = torch.randn(3, 16, 32)
    attention = torch.softmax(torch.randn(3, 4, 16), dim=-1)
    concepts = torch.randn(3, 5, 24)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    scores = model.local_similarity(patches, attention, concepts, mask)
    assert scores.shape == (3, 3)
    scores.sum().backward()
    assert model.visual_projector[0].weight.grad is not None
    assert model.text_projector[0].weight.grad is not None


def test_patch_scoring_shape():
    model = DenseStudent(vision_dim=32, text_dim=24, hidden_dim=16, embed_dim=12)
    patches = torch.randn(2, 16, 32)
    attention = torch.softmax(torch.randn(2, 4, 16), dim=-1)
    classes = torch.randn(7, 24)
    scores = model.score_patches(patches, attention, classes, attention_weight=0.2)
    assert scores.shape == (2, 16, 7)
