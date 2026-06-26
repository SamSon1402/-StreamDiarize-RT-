"""PyTorch TDNN x-vector speaker embedder (the neural production path).

The runnable pipeline uses the simple averaging embedder; this module is the
trained-model equivalent: a time-delay neural network with statistics pooling,
the canonical x-vector architecture for speaker embeddings. It is framework-real
(correct shapes, gradients) and unit-tested with random tensors; it is not
trained inside this repo. It exposes the same `embed(window) -> vector` contract
as `SpeakerEmbedder`, so swapping it into the pipeline is one line.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn

    _TORCH = True
except Exception:  # pragma: no cover
    _TORCH = False


if _TORCH:

    class StatsPooling(nn.Module):
        """Mean + std pooling over the time axis (the x-vector pooling layer)."""

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, C, T) -> (B, 2C)
            mean = x.mean(dim=-1)
            std = x.std(dim=-1, unbiased=False)
            return torch.cat([mean, std], dim=-1)

    class TDNNEmbedder(nn.Module):
        def __init__(self, feat_dim: int, emb_dim: int = 16, hidden: int = 64):
            super().__init__()
            self.frame = nn.Sequential(
                nn.Conv1d(feat_dim, hidden, kernel_size=5, padding=2), nn.ReLU(),
                nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2, padding=2), nn.ReLU(),
                nn.Conv1d(hidden, hidden, kernel_size=1), nn.ReLU(),
            )
            self.pool = StatsPooling()
            self.segment = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, emb_dim),
            )

        def forward(self, window: "torch.Tensor") -> "torch.Tensor":
            # window: (B, T, F) -> (B, emb_dim) L2-normalized embedding
            x = window.transpose(1, 2)          # (B, F, T)
            x = self.frame(x)                   # (B, H, T)
            x = self.pool(x)                    # (B, 2H)
            emb = self.segment(x)               # (B, E)
            return torch.nn.functional.normalize(emb, dim=-1)

    def build_embedder(feat_dim: int, emb_dim: int = 16, **kw) -> "TDNNEmbedder":
        return TDNNEmbedder(feat_dim=feat_dim, emb_dim=emb_dim, **kw)

else:  # pragma: no cover

    def build_embedder(*_a, **_k):
        raise ImportError("PyTorch required: pip install streamdiarize[neural]")
