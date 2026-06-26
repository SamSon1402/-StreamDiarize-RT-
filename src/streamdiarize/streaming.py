"""The streaming pipeline: chunk in, speaker-attributed events out.

Audio is consumed one `chunk_ms` buffer at a time, mimicking a real-time stream.
For each chunk the pipeline runs VAD, maintains the current speech turn, computes
a running speaker embedding, and assigns a speaker online. When a turn ends (the
speaker changes or speech stops) it finalizes: commits the speaker to the
diarizer and asks the transcriber for the span's text.

Latency is measured honestly: per-chunk processing time is timed with
`perf_counter`, and end-to-end emit latency is modelled as the streaming buffer
(`chunk_ms`, unavoidable) plus the processing time of the finalizing chunk. The
real-time factor (RTF) is total processing time over audio duration.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .asr.base import Transcriber
from .audio.synthetic import Conversation, Segment
from .config import ExperimentConfig
from .diarization.online import OnlineDiarizer
from .embedding import SpeakerEmbedder
from .vad import EnergyVAD


@dataclass
class StreamEvent:
    start: int
    end: int
    speaker: int            # hypothesized speaker label
    text: str
    emit_latency_ms: float  # modelled end-to-end latency for this final emit
    t_emit_ms: int          # audio time at which it was emitted


@dataclass
class StreamResult:
    events: list[StreamEvent]
    hyp_segments: list[Segment]      # (start, end, speaker) hypothesis timeline
    chunk_proc_ms: list[float]       # processing time per chunk
    audio_ms: int
    n_speakers_hyp: int
    rtf: float = field(init=False)

    def __post_init__(self):
        total_proc = sum(self.chunk_proc_ms) or 1e-9
        self.rtf = total_proc / max(self.audio_ms, 1)


class StreamingPipeline:
    def __init__(self, cfg: ExperimentConfig, transcriber: Transcriber):
        self.cfg = cfg
        self.transcriber = transcriber
        self.vad = EnergyVAD(cfg.stream.vad_threshold)
        self.embedder = SpeakerEmbedder()
        self.diarizer = OnlineDiarizer(cfg.stream.cluster_threshold)
        self.frames_per_chunk = max(1, cfg.stream.chunk_ms // cfg.audio.frame_ms)
        self.embed_frames = max(1, cfg.stream.embed_window_ms // cfg.audio.frame_ms)

    def run(self, conv: Conversation) -> StreamResult:
        frames = conv.frames
        fm = self.cfg.audio.frame_ms
        events: list[StreamEvent] = []
        hyp_segments: list[Segment] = []
        chunk_proc_ms: list[float] = []

        # state for the current speech turn
        turn_start: int | None = None
        turn_label: int | None = None
        turn_frames: list[np.ndarray] = []

        def finalize(end_frame: int, proc_ms: float):
            nonlocal turn_start, turn_label, turn_frames
            if turn_start is None or turn_label is None:
                return
            emb = self.embedder.embed(np.stack(turn_frames))
            committed = self.diarizer.commit(emb, turn_label)
            text = self.transcriber.transcribe_span(turn_start, end_frame)
            t_emit = end_frame * fm
            emit_latency = self.cfg.stream.chunk_ms + proc_ms
            events.append(StreamEvent(
                start=turn_start, end=end_frame, speaker=committed,
                text=text, emit_latency_ms=round(emit_latency, 2), t_emit_ms=t_emit,
            ))
            hyp_segments.append(Segment(start=turn_start, end=end_frame, speaker=committed, text=text))
            turn_start, turn_label, turn_frames = None, None, []

        n = frames.shape[0]
        for c0 in range(0, n, self.frames_per_chunk):
            c1 = min(n, c0 + self.frames_per_chunk)
            t0 = time.perf_counter()
            for fi in range(c0, c1):
                frame = frames[fi]
                if self.vad.is_speech(frame):
                    if turn_start is None:
                        turn_start = fi
                        turn_frames = []
                    turn_frames.append(frame)
                    # online label using a running embedding (read-only predict)
                    if len(turn_frames) >= self.embed_frames:
                        emb = self.embedder.embed(np.stack(turn_frames[-self.embed_frames:]))
                        label, _ = self.diarizer.predict(emb)
                        if turn_label is None:
                            turn_label = label
                        elif label != -1 and label != turn_label:
                            # speaker change detected mid-stream -> close previous turn
                            proc = (time.perf_counter() - t0) * 1000
                            finalize(fi, proc)
                            turn_start, turn_frames, turn_label = fi, [frame], label
                else:
                    if turn_start is not None:
                        if turn_label is None:
                            turn_label = -1  # short turn, never embedded; let diarizer decide
                        proc = (time.perf_counter() - t0) * 1000
                        finalize(fi, proc)
            chunk_proc_ms.append((time.perf_counter() - t0) * 1000)

        finalize(n, chunk_proc_ms[-1] if chunk_proc_ms else 0.0)

        return StreamResult(
            events=events, hyp_segments=hyp_segments, chunk_proc_ms=chunk_proc_ms,
            audio_ms=conv.duration_ms, n_speakers_hyp=self.diarizer.n_speakers,
        )
