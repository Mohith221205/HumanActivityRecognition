import time

import numpy as np
import pytest
from conftest import make_pose, make_session

from har.data import load_session
from har.engine import Engine, Recorder
from har.features import session_windows
from har.recognizer import NOT_VISIBLE, OK, SEARCHING, UNFAMILIAR, WARMING_UP, Recognizer
from har.server import create_app
from har.sources import Frame


def feed(recognizer, session, offset=0.0):
    return [recognizer.update(k, t + offset, session.aspect)
            for k, t in zip(session.keypoints, session.times)]


@pytest.mark.parametrize("activity", ["standing", "walking"])
def test_recognises_activity_at_other_positions_and_frame_rates(bundle, activity):
    for fps, shift in [(12, 0.2), (30, -0.2)]:
        results = feed(Recognizer(bundle), make_session(activity, 6, fps, shift=shift, seed=9))
        assert results[0].status == WARMING_UP
        assert (results[-1].status, results[-1].activity) == (OK, activity)


def test_live_windows_match_training_windows(bundle):
    session = make_session("walking", 5, seed=3)
    seen = []

    class Spy:
        def predict_proba(self, w):
            seen.append(w[0])
            return np.array([[1.0, 0.0]])

    feed(Recognizer({**bundle, "model": Spy()}), session)
    expected = session_windows(session, hop=0.04)[0]
    for window in seen:
        assert np.abs(expected - window).max((1, 2, 3)).min() < 1e-9


def test_person_leaving_clears_the_answer(bundle):
    r = Recognizer(bundle)
    feed(r, make_session(seconds=4))
    assert r.update(None, 4.1, 4 / 3).status == OK          # a brief dropout is ignored
    assert r.update(None, 5.0, 4 / 3).status == SEARCHING


def test_says_so_when_legs_are_out_of_view(bundle):
    session = make_session(seconds=4)
    session.keypoints[..., 1] += 0.3
    result = feed(Recognizer(bundle), session)[-1]
    assert (result.status, result.activity) == (NOT_VISIBLE, None)


def test_a_pose_unlike_the_training_data_is_not_given_a_label(bundle):
    session = make_session(seconds=4)
    # Lying down, which this model has never seen.
    x, y = session.keypoints[..., 0].copy(), session.keypoints[..., 1].copy()
    session.keypoints[..., 0], session.keypoints[..., 1] = 0.5 + (y - 0.5) * 3 / 4, 0.5 + (x - 0.5) * 4 / 3
    result = feed(Recognizer(bundle), session)[-1]
    assert (result.status, result.activity) == (UNFAMILIAR, None)


def frames(seconds, start=0.0, pose=make_pose, fps=20):
    for t in np.arange(start, start + seconds, 1 / fps):
        yield Frame(np.zeros((48, 64, 3), np.uint8), pose(t=t) if pose else None, t)


def test_recorder_saves_a_good_take(tmp_path):
    r = Recorder(tmp_path)
    r.start("Sam", "Walking", seconds=5, countdown=2)
    for f in frames(8):
        r.update(f)
    assert r.state == "saved"
    s = load_session(next(tmp_path.glob("*.npz")))
    assert (s.activity, s.person) == ("walking", "Sam")
    assert s.seconds == pytest.approx(5, abs=0.2)


def test_recorder_rejects_a_take_nobody_is_in(tmp_path):
    r = Recorder(tmp_path)
    r.start("sam", "walking", 5, 0)
    for f in frames(6, pose=None):
        r.update(f)
    assert r.state == "failed" and not list(tmp_path.iterdir())


@pytest.mark.parametrize("person, activity, seconds", [
    ("", "walking", 10), ("sam", "../evil", 10), ("sam", "walking", 1), ("sam", "walking", float("nan"))])
def test_recorder_rejects_bad_input(tmp_path, person, activity, seconds):
    with pytest.raises(ValueError):
        Recorder(tmp_path).start(person, activity, seconds, 0)


@pytest.fixture
def client(bundle, tmp_path):
    engine = Engine(frames(5), bundle, folder=tmp_path)
    app = create_app(engine, {**bundle, "metrics": None}, "camera", sessions=lambda: [make_session()])
    return app.test_client(), engine


def test_server_streams_results(client):
    http, engine = client
    engine.start().thread.join(20)
    assert engine.state["error"] is None and engine.state["activity"] == "standing"
    assert b'"running": false' in http.get("/api/events").data
    assert http.get("/stream.mjpg").data.startswith(b"--frame")
    assert http.get("/api/info").json["activities"] == ["standing", "walking"]
    assert http.get("/api/sessions").json[0]["activity"] == "standing"
    assert http.get("/").status_code == 200


def test_server_recording_rules(client):
    http, engine = client
    start = {"person": "sam", "activity": "walking", "seconds": 10}
    assert http.post("/api/recording/start", data="x").status_code == 415
    assert http.post("/api/recording/start", json={"person": "sam"}).status_code == 400
    assert http.post("/api/recording/start", json=start).status_code == 200
    assert http.post("/api/recording/start", json=start).status_code == 409
    assert http.post("/api/recording/cancel", json={}).status_code == 200
    engine.can_record = False
    assert http.post("/api/recording/start", json=start).status_code == 409


def test_server_ignores_other_host_names(client):
    assert client[0].get("/api/info", headers={"Host": "evil.example"}).status_code == 400


def test_engine_reports_camera_errors(bundle):
    def broken():
        raise RuntimeError("Cannot open camera 0")
        yield

    engine = Engine(broken(), bundle).start()
    engine.thread.join(5)
    time.sleep(0)
    assert engine.state["running"] is False and "camera" in engine.state["error"]
