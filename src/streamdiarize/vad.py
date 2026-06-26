"""Energy-based voice activity detection on feature frames.

A real system uses a trained VAD; here, speech frames carry a unit-norm speaker
prototype while silence frames are low-energy noise, so a frame-norm threshold
separates them cleanly. The interface (`is_speech`) is what a neural VAD would
expose, so it swaps in without touching the pipeline.
"""
from __future__ import annotations

import numpy as np


class EnergyVAD:
    def __init__(self, threshold: float):
        self.threshold = threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        return float(np.linalg.norm(frame)) >= self.threshold

    def mask(self, frames: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(frames, axis=1)
        return norms >= self.threshold
