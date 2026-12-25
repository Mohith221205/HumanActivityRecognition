"""Where frames come from: a camera, a video file, or a replayed recording."""

import time
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from .data import ROOT
from .skeleton import BONES, LANDMARK_IDS, MIN_VISIBILITY

POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")


@dataclass
class Frame:
    image: np.ndarray             # BGR
    keypoints: np.ndarray | None  # (15, 3), or None if nobody was found
    time: float                   # seconds

    @property
    def aspect(self):
        return self.image.shape[1] / self.image.shape[0]


class PoseEstimator:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not POSE_MODEL.exists():
            POSE_MODEL.parent.mkdir(parents=True, exist_ok=True)
            partial = POSE_MODEL.with_suffix(".part")
            urllib.request.urlretrieve(POSE_MODEL_URL, partial)
            partial.replace(POSE_MODEL)
        self._mp, self._last_ms = mp, -1
        self._detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO))

    def __call__(self, image, t):
        self._last_ms = max(self._last_ms + 1, int(t * 1000))  # must always increase
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        found = self._detector.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), self._last_ms)
        if not found.pose_landmarks:
            return None
        body = found.pose_landmarks[0]
        return np.array([(body[i].x, body[i].y, body[i].visibility or 0.0) for i in LANDMARK_IDS])

    def close(self):
        self._detector.close()


def camera_frames(index=0):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {index}. Is another app using it?")
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer the newest frame
        pose, start, failures = PoseEstimator(), time.monotonic(), 0
        try:
            while True:
                ok, image = camera.read()
                if not ok:
                    failures += 1
                    if failures > 30:
                        raise RuntimeError("The camera stopped sending pictures.")
                    time.sleep(0.03)
                    continue
                failures = 0
                t = time.monotonic() - start
                yield Frame(image, pose(image, t), t)
        finally:
            pose.close()
    finally:
        camera.release()


def video_frames(path, realtime=True):
    """Frames of a video file. In real time, frames are skipped to keep up."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30.0
        pose, start, i = PoseEstimator(), time.monotonic(), 0
        try:
            while video.grab():
                t, i = i / fps, i + 1
                if realtime:
                    ahead = t - (time.monotonic() - start)
                    if ahead > 0:
                        time.sleep(ahead)
                    elif ahead < -1 / fps:
                        continue
                ok, image = video.retrieve()
                if ok:
                    yield Frame(image, pose(image, t), t)
        finally:
            pose.close()
    finally:
        video.release()


def replay_frames(sessions, clip_seconds=8.0, pause=1.0):
    """Loop through a clip of each recording, drawn as a stick figure. No camera."""
    start = time.monotonic()
    while True:
        for s in sessions:
            middle = max(0.0, s.seconds / 2 - clip_seconds / 2) + s.times[0]
            chosen = (s.times >= middle) & (s.times < middle + clip_seconds)
            clip_start = time.monotonic() - start
            for t, keypoints in zip(s.times[chosen] - middle, s.keypoints[chosen]):
                delay = clip_start + t - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
                image = np.full((480, int(480 * s.aspect), 3), (32, 27, 24), np.uint8)
                yield Frame(image, keypoints, clip_start + t)
            time.sleep(pause)  # longer than MAX_GAP, so clips do not blend


def draw_skeleton(image, keypoints, color=(148, 184, 0)):
    height, width = image.shape[:2]
    points = np.clip(keypoints[:, :2] * [width, height], -1e4, 1e4).astype(int)
    seen = keypoints[:, 2] >= MIN_VISIBILITY
    thick = max(2, height // 200)
    for a, b in BONES:
        if seen[a] and seen[b]:
            cv2.line(image, points[a].tolist(), points[b].tolist(), color, thick, cv2.LINE_AA)
    for point in points[seen]:
        cv2.circle(image, point.tolist(), thick + 2, (255, 255, 255), -1, cv2.LINE_AA)
