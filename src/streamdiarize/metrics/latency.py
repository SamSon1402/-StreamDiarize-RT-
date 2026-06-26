"""Latency / real-time-factor statistics for a streaming run."""
from __future__ import annotations

from dataclasses import dataclass


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


@dataclass
class LatencyStats:
    rtf: float
    chunk_ms_p50: float
    chunk_ms_p95: float
    emit_ms_p50: float
    emit_ms_p95: float
    emit_ms_max: float
    within_budget: bool

    def as_dict(self) -> dict:
        return {
            "rtf": round(self.rtf, 4),
            "chunk_proc_ms_p50": round(self.chunk_ms_p50, 2),
            "chunk_proc_ms_p95": round(self.chunk_ms_p95, 2),
            "emit_latency_ms_p50": round(self.emit_ms_p50, 2),
            "emit_latency_ms_p95": round(self.emit_ms_p95, 2),
            "emit_latency_ms_max": round(self.emit_ms_max, 2),
            "within_budget": self.within_budget,
        }


def latency_stats(chunk_proc_ms: list[float], emit_ms: list[float], budget_ms: int, rtf: float) -> LatencyStats:
    return LatencyStats(
        rtf=rtf,
        chunk_ms_p50=_pct(chunk_proc_ms, 50),
        chunk_ms_p95=_pct(chunk_proc_ms, 95),
        emit_ms_p50=_pct(emit_ms, 50),
        emit_ms_p95=_pct(emit_ms, 95),
        emit_ms_max=max(emit_ms) if emit_ms else 0.0,
        within_budget=(_pct(emit_ms, 95) <= budget_ms),
    )
