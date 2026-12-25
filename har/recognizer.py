"""Live recognition: poses in, one steady answer out."""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import MAX_GAP, WINDOW_SECONDS, Smoother, window_at
from .skeleton import body_visible
from .training import MIN_CONFIDENCE

PREDICT_EVERY = 0.1   # seconds between predictions
SETTLE_SECONDS = 0.4  # averaging time for probabilities, to stop flicker

SEARCHING, WARMING_UP, NOT_VISIBLE, UNFAMILIAR, UNCERTAIN, OK = (
    "searching", "warming_up", "not_visible", "unfamiliar", "uncertain", "ok")

MESSAGES = {
    SEARCHING: "Looking for a person",
    WARMING_UP: "Watching movement",
    NOT_VISIBLE: "Step back so your shoulders, hips and feet are in view",
    UNFAMILIAR: "This does not match any activity I was trained on",
    UNCERTAIN: "Not sure",
    OK: "",
}


@dataclass
class Result:
    status: str = SEARCHING
    activity: str | None = None
    confidence: float = 0.0
    probabilities: dict = field(default_factory=dict)

    @property
    def message(self):
        return MESSAGES[self.status]


class Recognizer:
    def __init__(self, bundle):
        self.model, self.activities = bundle["model"], bundle["activities"]
        self.familiarity = bundle["familiarity"]
        self.reset()

    def reset(self):
        self.history = deque()
        self.smoother = Smoother()
        self.average = self.distance = None
        self.predicted_at = -math.inf
        self.result = Result()

    def update(self, keypoints, t, aspect):
        """Feed one frame. `keypoints` is (15, 3), or None if nobody was found."""
        last = self.history[-1][0] if self.history else None
        if last is not None and (t - last > MAX_GAP or t <= last):
            self.reset()
        if keypoints is None:
            return self.result
        self.history.append((t, self.smoother.step(keypoints, t)))
        # Keep one frame older than the window so its start can be interpolated.
        while len(self.history) > 2 and self.history[1][0] <= t - WINDOW_SECONDS:
            self.history.popleft()
        if t - self.predicted_at >= PREDICT_EVERY - 1e-6:
            self.result = self._predict(t, aspect)
        return self.result

    def _predict(self, t, aspect):
        elapsed, self.predicted_at = t - self.predicted_at, t
        times = np.array([h[0] for h in self.history])
        keypoints = np.array([h[1] for h in self.history])
        window = window_at(times, keypoints, aspect, t)
        if window is None:
            self.average = self.distance = None
            recent = body_visible(keypoints[times > t - MAX_GAP]).mean()
            full = t - times[0] >= WINDOW_SECONDS
            return Result(NOT_VISIBLE if full or recent < 0.5 else WARMING_UP)
        now = self.model.predict_proba(window[None])[0]
        distance = float(self.familiarity.distance(window[None])[0])
        if self.average is None:
            self.average, self.distance = now, distance
        else:
            alpha = 1 - math.exp(-elapsed / SETTLE_SECONDS)
            self.average = alpha * now + (1 - alpha) * self.average
            self.distance = alpha * distance + (1 - alpha) * self.distance
        if self.distance > self.familiarity.limit:
            return Result(UNFAMILIAR)
        best = int(self.average.argmax())
        confidence = float(self.average[best])
        probabilities = {a: float(p) for a, p in zip(self.activities, self.average)}
        if confidence < MIN_CONFIDENCE:
            return Result(UNCERTAIN, None, confidence, probabilities)
        return Result(OK, self.activities[best], confidence, probabilities)
