"""Speaker embedding extraction.

`SpeakerEmbedder` averages the active frames of a window and L2-normalizes the
result. On synthetic audio this recovers the speaker prototype direction; on real
audio you would replace it with a trained x-vector / d-vector model exposing the
same `embed(window) -> vector` contract. A PyTorch TDNN x-vector skeleton is
provided in `embedding_torch.py` to show that path.
"""
from __future__ import annotations

import numpy as np


def l2_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


class SpeakerEmbedder:
    def embed(self, window: np.ndarray) -> np.ndarray:
        """window: (W, D) active speech frames -> (D,) unit embedding."""
        if window.shape[0] == 0:
            raise ValueError("cannot embed an empty window")
        return l2_normalize(window.mean(axis=0))
