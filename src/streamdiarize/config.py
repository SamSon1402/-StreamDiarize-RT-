"""Configuration for the streaming diarization pipeline.

Timing is expressed in milliseconds and converted to frames once, here, so the
rest of the code reasons in frames. `chunk_ms` is the streaming buffer: the
engine cannot emit faster than one chunk of audio arrives, so it is the floor on
end-to-end latency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class AudioConfig:
    frame_ms: int = 20          # feature frame resolution
    embed_dim: int = 16         # speaker embedding dimension
    speech_noise: float = 0.15  # per-frame noise on speech frames
    silence_noise: float = 0.05 # per-frame noise on silence frames


@dataclass
class StreamConfig:
    chunk_ms: int = 200         # streaming buffer (latency floor)
    embed_window_ms: int = 240  # window used to compute a speaker embedding
    vad_threshold: float = 0.6  # frame-energy threshold for speech/non-speech
    cluster_threshold: float = 0.5  # cosine similarity to join an existing speaker
    latency_budget_ms: int = 300    # target end-to-end latency


@dataclass
class ExperimentConfig:
    name: str
    scenario: str = "clinic"
    seed: int = 1337
    audio: AudioConfig = field(default_factory=AudioConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=raw["name"],
            scenario=raw.get("scenario", "clinic"),
            seed=int(raw.get("seed", 1337)),
            audio=AudioConfig(**(raw.get("audio") or {})),
            stream=StreamConfig(**(raw.get("stream") or {})),
        )

    def to_dict(self) -> dict:
        return asdict(self)
