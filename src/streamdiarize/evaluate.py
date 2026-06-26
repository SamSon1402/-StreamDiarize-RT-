"""End-to-end evaluation: run the stream, score DER and latency."""
from __future__ import annotations

from dataclasses import dataclass

from .asr.replay import ReplayTranscriber
from .audio.synthetic import build_conversation
from .config import ExperimentConfig
from .metrics.der import DERResult, diarization_error_rate
from .metrics.latency import LatencyStats, latency_stats
from .repro import capture_env, set_seed
from .streaming import StreamingPipeline, StreamResult


@dataclass
class EvalResult:
    name: str
    scenario: str
    n_speakers_ref: int
    n_speakers_hyp: int
    der: DERResult
    latency: LatencyStats
    stream: StreamResult
    env: dict

    def summary(self) -> dict:
        return {
            "name": self.name,
            "scenario": self.scenario,
            "speakers_ref": self.n_speakers_ref,
            "speakers_hyp": self.n_speakers_hyp,
            **self.der.as_dict(),
            **self.latency.as_dict(),
        }


def run_eval(cfg: ExperimentConfig) -> EvalResult:
    set_seed(cfg.seed)
    conv = build_conversation(cfg.scenario, cfg.audio, cfg.seed)
    transcriber = ReplayTranscriber(conv.segments)
    pipeline = StreamingPipeline(cfg, transcriber)
    result = pipeline.run(conv)

    der = diarization_error_rate(conv.segments, result.hyp_segments, conv.n_frames)
    emit_ms = [e.emit_latency_ms for e in result.events]
    lat = latency_stats(result.chunk_proc_ms, emit_ms, cfg.stream.latency_budget_ms, result.rtf)

    return EvalResult(
        name=cfg.name,
        scenario=cfg.scenario,
        n_speakers_ref=len({s.speaker for s in conv.segments}),
        n_speakers_hyp=result.n_speakers_hyp,
        der=der,
        latency=lat,
        stream=result,
        env=capture_env(cfg.seed),
    )
