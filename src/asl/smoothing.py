"""Temporal smoothing for the live demo: majority vote over the last N frames.

Stabilises the displayed prediction so the label/box don't flicker frame-to-frame.
Pure-Python (collections only) so it is trivially unit-testable.
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Optional, Tuple


class PredictionSmoother:
    """Sliding-window majority vote over recent top-1 predictions.

    Each call to ``update`` pushes the current frame's best (class_id, confidence)
    and returns the smoothed (class_id, avg_confidence_for_that_class). Frames with
    no detection push ``None`` so that a sign that disappears decays out of the
    window after N frames instead of sticking.

    Args:
        window:    number of recent frames to vote over (N). Larger = steadier but
                   slower to react. Typical 5-15 at 15-30 FPS.
        min_votes: minimum number of votes the winning class needs before it is
                   emitted (suppresses single-frame false positives). Defaults to
                   majority of the window.
    """

    def __init__(self, window: int = 8, min_votes: Optional[int] = None) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.min_votes = min_votes if min_votes is not None else (window // 2 + 1)
        self._ids: Deque[Optional[int]] = deque(maxlen=window)
        self._confs: Deque[float] = deque(maxlen=window)

    def update(
        self, class_id: Optional[int], confidence: float = 0.0
    ) -> Tuple[Optional[int], float]:
        """Add one frame's top prediction; return the smoothed (class_id, conf).

        Returns (None, 0.0) when no class clears ``min_votes``.
        """
        self._ids.append(class_id)
        self._confs.append(float(confidence) if class_id is not None else 0.0)

        votes = Counter(i for i in self._ids if i is not None)
        if not votes:
            return None, 0.0

        winner, count = votes.most_common(1)[0]
        if count < self.min_votes:
            return None, 0.0

        # Average confidence across the frames that voted for the winner.
        confs = [c for i, c in zip(self._ids, self._confs) if i == winner]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        return winner, avg_conf

    def reset(self) -> None:
        self._ids.clear()
        self._confs.clear()
