from streamdiarize.audio.synthetic import Segment
from streamdiarize.metrics.der import diarization_error_rate


def seg(start, end, spk):
    return Segment(start=start, end=end, speaker=spk, text="")


REF = [seg(0, 10, 0), seg(10, 20, 1)]  # 20 ref speech frames, silence [20,30)
N = 30


def test_identical_is_zero():
    r = diarization_error_rate(REF, REF, N)
    assert r.der == 0.0


def test_label_permutation_is_zero_after_mapping():
    # same partition, different label ids -> optimal mapping recovers it
    hyp = [seg(0, 10, 1), seg(10, 20, 0)]
    r = diarization_error_rate(REF, hyp, N)
    assert r.der == 0.0
    assert r.mapping[1] == 0 and r.mapping[0] == 1


def test_missed_speech():
    hyp = [seg(0, 10, 0)]  # second speaker's 10 frames are missed
    r = diarization_error_rate(REF, hyp, N)
    assert abs(r.missed - 0.5) < 1e-9
    assert abs(r.der - 0.5) < 1e-9


def test_false_alarm():
    # hyp speaks during the reference silence [20,30)
    hyp = [seg(0, 10, 0), seg(10, 20, 1), seg(20, 30, 0)]
    r = diarization_error_rate(REF, hyp, N)
    assert abs(r.false_alarm - 0.5) < 1e-9
    assert abs(r.der - 0.5) < 1e-9


def test_speaker_confusion():
    # hyp merges both reference speakers into one -> half the co-speech is confused
    hyp = [seg(0, 20, 0)]
    r = diarization_error_rate(REF, hyp, N)
    assert abs(r.confusion - 0.5) < 1e-9
    assert abs(r.der - 0.5) < 1e-9
