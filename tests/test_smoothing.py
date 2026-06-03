"""Unit tests for the prediction smoother (no heavy deps required).

Run:  pytest -q   (or)   python -m pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asl.smoothing import PredictionSmoother  # noqa: E402


def test_majority_vote_emits_dominant_class():
    sm = PredictionSmoother(window=5, min_votes=3)
    # 3 of the last 5 are class 1 -> should emit class 1
    seq = [(1, 0.9), (1, 0.8), (2, 0.5), (1, 0.7), (2, 0.6)]
    out = None
    for cid, conf in seq:
        out = sm.update(cid, conf)
    assert out[0] == 1
    assert 0.7 <= out[1] <= 0.9  # averaged confidence of the winning class


def test_below_min_votes_returns_none():
    sm = PredictionSmoother(window=5, min_votes=4)
    for cid in [1, 2, 3, 1, 2]:  # no class reaches 4 votes
        out = sm.update(cid, 0.9)
    assert out[0] is None


def test_none_frames_decay_window():
    sm = PredictionSmoother(window=3, min_votes=2)
    sm.update(1, 0.9)
    sm.update(1, 0.9)
    assert sm.update(1, 0.9)[0] == 1
    # three misses flush the window
    sm.update(None)
    sm.update(None)
    out = sm.update(None)
    assert out[0] is None


def test_window_must_be_positive():
    try:
        PredictionSmoother(window=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for window=0")
