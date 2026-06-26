"""Deterministic synthetic multi-speaker conversations.

A diarization benchmark needs multi-talker audio with a known "who spoke when"
timeline. Real conversational audio is large, private and impossible to ship, so
we synthesize a conversation whose ground truth we control exactly:

  * each speaker gets an orthonormal prototype embedding (well separated);
  * a turn is a run of speech frames = prototype + noise;
  * turns are separated by low-energy silence;
  * the reference timeline (start, end, speaker, text) is recorded frame-exact.

The structure mirrors real speaker-embedding pipelines: averaging the frames of a
turn recovers that speaker's direction, which is what a trained x-vector / d-vector
model produces from real audio. Swapping in a real embedder is a single seam
(`SpeakerEmbedder`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AudioConfig

# French phrase banks per scenario — ties the demo to Reson8's target domains.
SCENARIOS = {
    "clinic": {
        "speakers": ["Médecin", "Patient"],
        "turns": [
            (0, "bonjour qu est ce qui vous amène aujourd hui"),
            (1, "j ai une douleur thoracique depuis deux jours"),
            (0, "on va faire un électrocardiogramme tout de suite"),
            (1, "j ai aussi pris du paracétamol sans effet"),
            (0, "je note une légère tachycardie à l examen"),
            (1, "est ce que c est grave docteur"),
            (0, "nous allons surveiller cela de près"),
        ],
    },
    "deposition": {
        "speakers": ["Avocat", "Témoin", "Juge"],
        "turns": [
            (0, "pouvez vous décrire le contrat de nantissement"),
            (1, "oui il portait sur l usufruit du bien"),
            (2, "maître restez sur les faits s il vous plaît"),
            (0, "le demandeur a t il été débouté en première instance"),
            (1, "oui selon l assignation déposée au tribunal"),
            (2, "la cour prend note de cette déclaration"),
        ],
    },
    "support": {
        "speakers": ["Agent", "Client"],
        "turns": [
            (0, "bonjour vous appelez pour quel produit"),
            (1, "j ai une rétrofacturation sur mon abonnement"),
            (0, "je vérifie votre dossier dans le système"),
            (1, "merci j aimerais éviter une escalade"),
            (0, "pas de souci je corrige cela immédiatement"),
        ],
    },
}


@dataclass
class Segment:
    start: int          # start frame (inclusive)
    end: int            # end frame (exclusive)
    speaker: int        # ground-truth speaker index
    text: str


@dataclass
class Conversation:
    frames: np.ndarray          # (T, D) feature frames
    segments: list[Segment]     # ground-truth speaker timeline
    speaker_names: list[str]
    n_frames: int
    frame_ms: int

    @property
    def duration_ms(self) -> int:
        return self.n_frames * self.frame_ms


def _orthonormal_prototypes(k: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """k well-separated unit vectors (orthonormal where dim >= k)."""
    mat = rng.standard_normal((dim, max(k, dim)))
    q, _ = np.linalg.qr(mat)             # columns orthonormal
    return q[:, :k].T                    # (k, dim)


def build_conversation(scenario: str, cfg: AudioConfig, seed: int) -> Conversation:
    if scenario not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario!r}; have {sorted(SCENARIOS)}")
    spec = SCENARIOS[scenario]
    names = spec["speakers"]
    k = len(names)
    rng = np.random.default_rng(seed)
    protos = _orthonormal_prototypes(k, cfg.embed_dim, rng)

    frames: list[np.ndarray] = []
    segments: list[Segment] = []
    cursor = 0

    # short leading silence
    for _ in range(8):
        frames.append(rng.normal(0, cfg.silence_noise, cfg.embed_dim).astype(np.float32))
    cursor = len(frames)

    for spk, text in spec["turns"]:
        dur = 14 + len(text.split()) * 6 + int(rng.integers(0, 8))  # frames of speech
        start = cursor
        proto = protos[spk]
        for _ in range(dur):
            frames.append((proto + rng.normal(0, cfg.speech_noise, cfg.embed_dim)).astype(np.float32))
        end = len(frames)
        segments.append(Segment(start=start, end=end, speaker=spk, text=text))
        cursor = end
        # inter-turn silence
        for _ in range(int(rng.integers(6, 12))):
            frames.append(rng.normal(0, cfg.silence_noise, cfg.embed_dim).astype(np.float32))
        cursor = len(frames)

    arr = np.stack(frames)
    return Conversation(
        frames=arr, segments=segments, speaker_names=names,
        n_frames=arr.shape[0], frame_ms=cfg.frame_ms,
    )
