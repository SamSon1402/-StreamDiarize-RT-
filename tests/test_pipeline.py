import numpy as np

from streamdiarize.config import ExperimentConfig
from streamdiarize.diarization.online import OnlineDiarizer, cosine
from streamdiarize.evaluate import run_eval
from streamdiarize.vad import EnergyVAD


def _cfg(scenario="clinic"):
    return ExperimentConfig(name=f"{scenario}-t", scenario=scenario, seed=1337)


# ---- online clustering ----
def test_clusterer_separates_orthogonal_speakers():
    d = OnlineDiarizer(threshold=0.5)
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    la = d.commit(a, d.predict(a)[0])
    lb = d.commit(b, d.predict(b)[0])
    assert la != lb
    assert d.n_speakers == 2


def test_clusterer_merges_same_speaker():
    d = OnlineDiarizer(threshold=0.5)
    a = np.array([1.0, 0.0, 0.0])
    l1 = d.commit(a, d.predict(a)[0])
    a_noisy = a + np.array([0.0, 0.05, 0.0])
    label, sim = d.predict(a_noisy)
    assert label == l1 and sim > 0.5
    assert d.n_speakers == 1


def test_cosine_bounds():
    assert abs(cosine(np.array([1, 0]), np.array([1, 0])) - 1.0) < 1e-9
    assert abs(cosine(np.array([1, 0]), np.array([0, 1]))) < 1e-9


# ---- VAD ----
def test_vad_distinguishes_speech_from_silence():
    vad = EnergyVAD(threshold=0.6)
    assert vad.is_speech(np.ones(16))          # high energy
    assert not vad.is_speech(np.zeros(16) + 0.01)  # near-silent


# ---- end-to-end ----
def test_pipeline_recovers_speakers_and_low_der():
    res = run_eval(_cfg("clinic"))
    assert res.n_speakers_hyp == res.n_speakers_ref == 2
    assert res.der.der < 0.10


def test_pipeline_three_speakers():
    res = run_eval(_cfg("deposition"))
    assert res.n_speakers_hyp == 3
    assert res.der.der < 0.10


def test_latency_within_budget():
    res = run_eval(_cfg("support"))
    assert res.latency.within_budget
    assert res.latency.rtf < 1.0  # faster than real time


def test_determinism_of_diarization():
    a = run_eval(_cfg("clinic"))
    b = run_eval(_cfg("clinic"))
    # timing (RTF) varies, but the diarization decisions must not
    assert a.der.der == b.der.der
    assert [e.speaker for e in a.stream.events] == [e.speaker for e in b.stream.events]
    assert [e.text for e in a.stream.events] == [e.text for e in b.stream.events]
