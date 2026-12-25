import joblib
import numpy as np
import pytest
from conftest import make_session

from har.training import Dataset, evaluate, load_model


def test_held_out_evaluation_separates_easy_activities():
    sessions = [make_session(a, 15, seed=i) for i in range(3) for a in ("standing", "walking")]
    r = evaluate(Dataset(sessions), ["logistic-regression"], jobs=1)["logistic-regression"]
    assert r["accuracy"] > 0.95
    assert len(r["per_recording"]) == 6 and r["untested"] == []


def test_a_group_is_never_in_its_own_training_data(monkeypatch):
    from har import training
    seen = []

    class Spy:
        prepare = staticmethod(lambda w: w)

        def fit(self, x, y):
            seen.append(len(y))
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, w):
            return np.full((len(w), len(self.classes_)), 1 / len(self.classes_))

    monkeypatch.setitem(training.CANDIDATES, "spy", Spy)
    sessions = [make_session(a, 10, person=p, name=f"{a}-{p}")
                for a in ("standing", "walking") for p in "xyz"]
    dataset = Dataset(sessions)
    evaluate(dataset, ["spy"], jobs=1)
    assert seen == [len(dataset.labels) * 2 // 3] * 3  # three people, one left out each time


def test_activity_with_one_recording_is_reported_as_untested():
    sessions = [make_session("standing", seed=0), make_session("standing", seed=1), make_session("walking")]
    r = evaluate(Dataset(sessions), ["logistic-regression"], jobs=1)["logistic-regression"]
    assert r["untested"] == ["walking"]


def test_recordings_without_a_visible_body_are_dropped():
    hidden = make_session("walking", name="hidden")
    hidden.keypoints[..., 1] += 0.4
    dataset = Dataset([make_session(), hidden])
    assert dataset.activities == ["standing"] and dataset.coverage["hidden"][0] == 0


def test_loading_a_missing_or_old_model_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="har train"):
        load_model(tmp_path / "none.joblib")
    joblib.dump({"model": None, "label_encoder": None}, tmp_path / "old.joblib")
    with pytest.raises(RuntimeError, match="har train"):
        load_model(tmp_path / "old.joblib")
