"""Online (streaming) speaker clustering.

Diarization here is online agglomerative clustering over speaker embeddings: each
embedding is compared by cosine similarity to the running centroid of every known
speaker. If the best match clears `threshold`, the embedding joins that speaker
and updates its centroid; otherwise a new speaker is created. This is the
streaming-friendly cousin of the offline spectral/AHC clustering used in batch
diarizers — it commits to a label the moment a turn ends, with no lookahead.

`predict` is read-only (used for low-latency partial labels mid-turn); `commit`
mutates the centroids (used once a turn is finalized) so transient noise during a
turn never corrupts a speaker model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class _Centroid:
    vec: np.ndarray
    count: int


@dataclass
class OnlineDiarizer:
    threshold: float
    centroids: list[_Centroid] = field(default_factory=list)

    def predict(self, emb: np.ndarray) -> tuple[int, float]:
        """Best existing speaker for an embedding without mutating state.

        Returns (label, similarity); label == -1 means "no speaker matches".
        """
        best_label, best_sim = -1, -1.0
        for i, c in enumerate(self.centroids):
            sim = cosine(emb, c.vec)
            if sim > best_sim:
                best_label, best_sim = i, sim
        if best_sim < self.threshold:
            return -1, best_sim
        return best_label, best_sim

    def commit(self, emb: np.ndarray, label: int) -> int:
        """Assign + update. label == -1 creates a new speaker. Returns final label."""
        if label == -1:
            self.centroids.append(_Centroid(vec=emb.copy(), count=1))
            return len(self.centroids) - 1
        c = self.centroids[label]
        c.count += 1
        # running mean of the centroid, kept unit-norm
        c.vec = c.vec + (emb - c.vec) / c.count
        c.vec = c.vec / (np.linalg.norm(c.vec) + 1e-8)
        return label

    @property
    def n_speakers(self) -> int:
        return len(self.centroids)
