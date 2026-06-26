"""Diarization Error Rate (DER) with optimal speaker-label mapping.

DER is the standard diarization metric:

    DER = (missed_speech + false_alarm + speaker_confusion) / total_reference_speech

The subtlety is that hypothesis speaker labels are arbitrary (the system's
"speaker 0" need not be the reference's "speaker 0"), so confusion can only be
counted after mapping hypothesis labels to reference labels *optimally*. With the
small speaker counts typical of meetings (2–5) we enumerate label permutations and
pick the mapping that maximizes agreement — provably optimal, and clearer than a
Hungarian solver. A greedy fallback covers the rare large-K case.

This frame-level DER uses a zero collar and assigns one speaker per frame (no
overlap modelling), which is the right simplification for non-overlapping turns;
overlap-aware scoring is noted as future work.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

SILENCE = -1


@dataclass
class DERResult:
    der: float
    missed: float
    false_alarm: float
    confusion: float
    total_ref_frames: int
    mapping: dict[int, int]     # hyp label -> ref label

    def as_dict(self) -> dict:
        return {
            "der": round(self.der * 100, 3),
            "missed": round(self.missed * 100, 3),
            "false_alarm": round(self.false_alarm * 100, 3),
            "confusion": round(self.confusion * 100, 3),
            "total_ref_frames": self.total_ref_frames,
        }


def timeline(segments, n_frames: int) -> np.ndarray:
    """Frame -> speaker id (or SILENCE), last writer wins on any overlap."""
    tl = np.full(n_frames, SILENCE, dtype=int)
    for seg in segments:
        tl[seg.start : seg.end] = seg.speaker
    return tl


def _best_mapping(ref: np.ndarray, hyp: np.ndarray) -> tuple[dict[int, int], int]:
    """Map hyp labels to ref labels to maximize frame agreement on co-speech frames."""
    both = (ref != SILENCE) & (hyp != SILENCE)
    ref_labels = sorted(set(ref[both].tolist()))
    hyp_labels = sorted(set(hyp[both].tolist()))
    if not hyp_labels:
        return {}, 0

    # confusion matrix: agree[h][r] = frames where hyp==h and ref==r
    agree = {h: {r: int(np.sum(both & (hyp == h) & (ref == r))) for r in ref_labels} for h in hyp_labels}

    if len(hyp_labels) <= 7:
        best_map, best_correct = {}, -1
        targets = ref_labels + [None] * max(0, len(hyp_labels) - len(ref_labels))
        for perm in set(permutations(targets, len(hyp_labels))):
            mapping = {h: r for h, r in zip(hyp_labels, perm) if r is not None}
            correct = sum(agree[h][mapping[h]] for h in mapping)
            if correct > best_correct:
                best_correct, best_map = correct, mapping
        return best_map, best_correct

    # greedy fallback for large speaker counts
    mapping, used = {}, set()
    for h in hyp_labels:
        cand = [(agree[h][r], r) for r in ref_labels if r not in used]
        if cand:
            _, r = max(cand)
            mapping[h] = r
            used.add(r)
    correct = sum(agree[h][mapping[h]] for h in mapping)
    return mapping, correct


def diarization_error_rate(ref_segments, hyp_segments, n_frames: int) -> DERResult:
    ref = timeline(ref_segments, n_frames)
    hyp = timeline(hyp_segments, n_frames)

    ref_speech = ref != SILENCE
    hyp_speech = hyp != SILENCE
    total_ref = int(ref_speech.sum())

    missed = int((ref_speech & ~hyp_speech).sum())          # ref speech, hyp silent
    false_alarm = int(~ref_speech.sum() if False else (hyp_speech & ~ref_speech).sum())

    mapping, correct = _best_mapping(ref, hyp)
    co_speech = int((ref_speech & hyp_speech).sum())
    confusion = co_speech - correct                          # mismatched speaker on co-speech

    denom = max(total_ref, 1)
    return DERResult(
        der=(missed + false_alarm + confusion) / denom,
        missed=missed / denom,
        false_alarm=false_alarm / denom,
        confusion=confusion / denom,
        total_ref_frames=total_ref,
        mapping=mapping,
    )
