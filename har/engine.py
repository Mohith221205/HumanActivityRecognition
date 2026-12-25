"""The loop behind the dashboard: read, recognise, record, publish."""

import re
import threading
import time
from collections import deque

import cv2
import numpy as np

from .data import SESSIONS_DIR, Session, new_session_name, save_session
from .features import MIN_VISIBLE
from .recognizer import OK, Recognizer
from .skeleton import body_visible
from .sources import draw_skeleton

TIMELINE_SECONDS = 60


class Recorder:
    """Guided recording: countdown, capture, quality check, save.

    Stores body keypoints only, never pictures.
    """

    def __init__(self, folder=SESSIONS_DIR):
        self.folder = folder
        self.state, self.message = "idle", ""
        self.left = 0.0

    def start(self, person, activity, seconds, countdown):
        person, activity = str(person).strip(), str(activity).strip().lower()
        for label, value in (("person", person), ("activity", activity)):
            if not re.fullmatch(r"\w[\w \-]{0,29}", value):
                raise ValueError(f"Enter a {label} name: letters, numbers, spaces or dashes, "
                                 "up to 30 characters.")
        if not (5 <= seconds <= 300 and 0 <= countdown <= 30):
            raise ValueError("Record for 5 to 300 seconds, with a countdown of up to 30.")
        if self.state in ("countdown", "recording"):
            raise RuntimeError("A recording is already running.")
        self.person, self.activity = person, activity
        self.seconds, self.countdown = seconds, countdown
        self.keypoints, self.times, self.frames = [], [], 0
        self.begin, self.left = None, countdown
        self.state, self.message = "countdown", ""

    def cancel(self):
        if self.state in ("countdown", "recording"):
            self.state, self.message = "idle", "Cancelled. Nothing was saved."

    def update(self, frame):
        if self.state not in ("countdown", "recording"):
            return
        if self.begin is None:
            self.begin = frame.time + self.countdown
        if frame.time < self.begin:
            self.left = self.begin - frame.time
            return
        self.state = "recording"
        self.left = self.begin + self.seconds - frame.time
        if self.left <= 0:
            self._finish(frame.aspect)
            return
        self.frames += 1
        if frame.keypoints is not None:
            self.keypoints.append(frame.keypoints)
            self.times.append(frame.time - self.begin)

    def _finish(self, aspect):
        visible = body_visible(np.array(self.keypoints)).sum() / self.frames if self.keypoints else 0
        if visible < MIN_VISIBLE:
            self.state = "failed"
            self.message = (f"Not saved: your body was in view for only {visible:.0%} of the time. "
                            "Step back and try again.")
            return
        session = Session(new_session_name(self.activity, self.person), self.activity,
                          np.array(self.keypoints), np.array(self.times), aspect, self.person)
        try:
            path = save_session(session, self.folder)
        except OSError as e:
            self.state, self.message = "failed", f"Not saved: {e}"
            return
        self.state, self.message = "saved", f"Saved {path.name}"


class Engine:
    def __init__(self, frames, bundle, mirror=True, can_record=True, folder=SESSIONS_DIR):
        self.frames, self.mirror, self.can_record = frames, mirror, can_record
        self.recognizer = Recognizer(bundle)
        self.recorder = Recorder(folder)
        self.changed = threading.Condition()
        self.jpeg, self.version = None, 0
        self.state = {"running": True, "error": None, "status": "starting"}
        self.segments = deque()  # [activity or None, start, end]
        self.ticks = deque(maxlen=30)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=5)

    def _run(self):
        error = None
        try:
            for frame in self.frames:
                if self._stop.is_set():
                    break
                self._step(frame)
        except Exception as e:  # shown on the dashboard rather than lost in a thread
            error = str(e) or type(e).__name__
        finally:
            self.frames.close()
        with self.changed:
            self.state = {**self.state, "running": False, "error": error}
            self.version += 1
            self.changed.notify_all()

    def _step(self, frame):
        result = self.recognizer.update(frame.keypoints, frame.time, frame.aspect)
        if frame.keypoints is not None:
            draw_skeleton(frame.image, frame.keypoints)
        image = cv2.flip(frame.image, 1) if self.mirror else frame.image
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self._track(result.activity if result.status == OK else None, frame.time)
        self.ticks.append(time.monotonic())
        span = self.ticks[-1] - self.ticks[0]
        with self.changed:
            self.recorder.update(frame)
            if ok:
                self.jpeg = jpeg.tobytes()
            self.state = {
                "running": True, "error": None,
                "status": result.status, "message": result.message,
                "activity": result.activity, "confidence": result.confidence,
                "probabilities": result.probabilities,
                "fps": (len(self.ticks) - 1) / span if span > 0 else 0,
                "now": frame.time, "timeline": [list(s) for s in self.segments],
                "recording": {"state": self.recorder.state, "message": self.recorder.message,
                              "left": max(0.0, self.recorder.left)},
            }
            self.version += 1
            self.changed.notify_all()

    def _track(self, activity, t):
        if self.segments and self.segments[-1][0] == activity and t - self.segments[-1][2] < 0.5:
            self.segments[-1][2] = t
        else:
            self.segments.append([activity, t, t])
        while self.segments[0][2] < t - TIMELINE_SECONDS:
            self.segments.popleft()

    def wait(self, seen, timeout=5):
        """Block until something newer than `seen`: (version, state, jpeg)."""
        with self.changed:
            self.changed.wait_for(lambda: self.version != seen, timeout)
            return self.version, self.state, self.jpeg
