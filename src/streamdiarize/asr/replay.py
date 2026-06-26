"""Deterministic replay transcriber for offline, reproducible runs.

The pipeline derives speech spans from its *own* VAD + diarization, then asks the
transcriber for the text of each span. The replay transcriber returns the text of
the ground-truth turn that best overlaps the queried span, standing in for a real
streaming ASR. A real model (faster-whisper streaming) implements the same
`transcribe_span` contract.
"""
from __future__ import annotations

from ..audio.synthetic import Segment


class ReplayTranscriber:
    name = "replay"

    def __init__(self, reference: list[Segment]):
        self._ref = reference

    def transcribe_span(self, start_frame: int, end_frame: int) -> str:
        best_text, best_overlap = "", 0
        for seg in self._ref:
            overlap = max(0, min(end_frame, seg.end) - max(start_frame, seg.start))
            if overlap > best_overlap:
                best_overlap, best_text = overlap, seg.text
        return best_text
