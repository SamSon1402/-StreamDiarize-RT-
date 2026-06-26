# StreamDiarize-RT

**Low-latency streaming multi-talker diarization.** Know *who said what, the moment
they say it* — a chunk-by-chunk streaming pipeline that attributes speech to
speakers online, scored with proper **DER** and end-to-end **latency / RTF**.

> Built as a demonstrator for Reson8's *Machine Learning Engineer* role and its
> public roadmap item: *voice-agent endpoints with low latency and streaming
> multi-talker speaker recognition.* Runs offline on a laptop CPU in under a
> second — no GPU, no audio download.

---

## What it does

```
  conversation (frames)              ┌──────────── StreamingPipeline ───────────┐
        │  one chunk_ms buffer  ───►  │ VAD → embed → online cluster → transcribe │ ──► events
        │   at a time (streaming)     └───────────────────────────────────────────┘   (speaker,
        ▼                                                                              text, latency)
  ground-truth "who spoke when"  ───────────────►  DER + latency evaluation
```

* **Streaming, not batch.** Audio is consumed one `chunk_ms` buffer at a time; the
  engine commits to a speaker label as each turn ends, with no lookahead. The
  buffer size is the honest floor on latency.
* **Online diarization.** Speaker embeddings are clustered incrementally by cosine
  similarity to running per-speaker centroids (`diarization/online.py`) — the
  streaming cousin of offline agglomerative clustering.
* **Real DER.** `metrics/der.py` computes Diarization Error Rate
  (missed + false-alarm + confusion) with **optimal speaker-label mapping**, since
  hypothesis speaker ids are arbitrary. Unit tests prove it catches each error type.
* **Honest latency.** Per-chunk processing is timed; end-to-end emit latency is
  modelled as the streaming buffer plus processing, and RTF = processing / audio.
* **Pluggable ASR + embedder.** Both sit behind one-method interfaces, so a real
  faster-whisper streamer and a trained x-vector model drop in unchanged.

## Quickstart

```bash
pip install -e .

streamdiarize stream --config configs/clinic.yaml     # live speaker-attributed transcript
streamdiarize eval   --config configs/deposition.yaml # DER + latency report
streamdiarize bench                                    # all scenarios
```

Live transcript (`stream`):

```
  live session · clinic  (clinic-rt)
    1.5s  Médecin   bonjour qu est ce qui vous amène aujourd hui  (+200ms)
    3.1s  Patient   j ai une douleur thoracique depuis deux jours  (+200ms)
    4.5s  Médecin   on va faire un électrocardiogramme tout de suite  (+200ms)
  speakers found 2/2 · DER 0.00% · RTF 0.001
```

Evaluation (`eval`):

```
  clinic-rt  · clinic · 2/2 speakers
  DER (total)             0.00%
    missed speech           0.00%
    false alarm             0.00%
    speaker confusion       0.00%
  RTF                     0.0009
  emit latency p50/p95    200 / 200 ms  ✓ within budget
```

## Why a synthetic conversation?

Conversational diarization audio is large, private and unshippable, so a benchmark
needs synthetic data whose ground truth you control. `audio/synthetic.py` gives
each speaker an orthonormal prototype embedding and emits turns of
prototype-plus-noise frames separated by silence, recording a frame-exact "who
spoke when" timeline. Averaging a turn's frames recovers the speaker direction —
the same thing a trained x-vector / d-vector model produces from real audio.

Going to real audio is a contained change: implement `SpeakerEmbedder.embed` with
the provided PyTorch TDNN x-vector (`embedding_torch.py`) and `Transcriber` with a
faster-whisper streamer. The streaming loop, online clustering, DER and latency
code are untouched.

## Layout

```
src/streamdiarize/
  config.py                 timing/threshold config (ms -> frames once)
  audio/synthetic.py        deterministic multi-speaker conversation + ground truth
  vad.py                    energy VAD (interface a neural VAD would expose)
  embedding.py              averaging speaker embedder (runnable path)
  embedding_torch.py        PyTorch TDNN x-vector embedder (neural path)
  diarization/online.py     online cosine clustering (predict / commit)
  asr/replay.py             deterministic replay transcriber (ASR is pluggable)
  streaming.py              the chunked streaming pipeline + latency telemetry
  metrics/der.py            DER with optimal speaker-label mapping
  metrics/latency.py        RTF + p50/p95 latency
  evaluate.py               run stream -> DER + latency
  cli.py                    stream / eval / bench
configs/                    clinic, deposition (3 speakers), support
tests/                      der correctness, clustering, vad, end-to-end, embedder
```

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

`test_der.py` is the one to read: it constructs reference/hypothesis timelines and
asserts DER correctly reports a label permutation as 0%, and isolates missed
speech, false alarm and speaker confusion at known rates. `test_pipeline.py`
checks the end-to-end pipeline recovers the right speaker count at <10% DER, stays
within the latency budget, and is deterministic in its diarization decisions.

## Notes / where this goes next

- **Overlap.** This frame-level DER assigns one speaker per frame (zero collar),
  correct for non-overlapping turns; overlap-aware scoring and overlapped-speech
  separation are the natural next step.
- **Real models.** The x-vector embedder and a streaming Whisper backend implement
  the existing interfaces; only those two files change.
- **GPU latency.** RTF here is CPU and tiny because the task is small; on real
  models you'd record device + backend (TensorRT / vLLM) in the env capture, which
  the evaluator already emits.
