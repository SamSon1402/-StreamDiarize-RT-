import pytest

torch = pytest.importorskip("torch")

from streamdiarize.embedding_torch import build_embedder


def test_embedder_output_shape_and_norm():
    B, T, F, E = 3, 40, 16, 16
    model = build_embedder(feat_dim=F, emb_dim=E)
    window = torch.randn(B, T, F)
    emb = model(window)
    assert emb.shape == (B, E)
    # x-vector embeddings are L2-normalized
    norms = emb.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(B), atol=1e-5)


def test_embedder_gradients_flow():
    model = build_embedder(feat_dim=16, emb_dim=16)
    window = torch.randn(2, 30, 16, requires_grad=True)
    model(window).sum().backward()
    assert window.grad is not None
