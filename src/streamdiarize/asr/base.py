"""Transcriber protocol — keeps ASR pluggable and the pipeline ASR-agnostic."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Transcriber(Protocol):
    name: str

    def transcribe_span(self, start_frame: int, end_frame: int) -> str:
        """Return text for a hypothesized speech span [start_frame, end_frame)."""
        ...
