import numpy as np
import pytest
from conftest import make_session

from har import data


def test_session_round_trip_and_no_overwrite(tmp_path):
    s = make_session("walking", person="sam", name="take")
    path = data.save_session(s, tmp_path)
    loaded = data.load_session(path)
    np.testing.assert_allclose(loaded.keypoints, s.keypoints, atol=1e-6)
    assert (loaded.activity, loaded.person, loaded.aspect) == ("walking", "sam", s.aspect)
    with pytest.raises(FileExistsError):
        data.save_session(s, tmp_path)


def test_recordings_of_one_person_stay_together():
    a, b = make_session(person="sam", name="a"), make_session(person="sam", name="b")
    assert a.group == b.group
    assert make_session(name="a").group != make_session(name="b").group


@pytest.mark.parametrize("columns, header", [(54, True), (66, False), (66, True)])
def test_legacy_csv(tmp_path, columns, header):
    rows = [",".join(f"{(i + c) / 200:.4f}" for c in range(columns)) + "," + label
            for i, label in enumerate(["sitting"] * 3 + ["walking"] * 2 + ["sitting"] * 4)]
    if header:
        rows.insert(0, ",".join(f"f{c}" for c in range(columns)) + ",label")
    path = tmp_path / "old.csv"
    path.write_text("\n".join(rows))
    sessions = data.load_legacy(path)
    assert [(s.activity, len(s.times)) for s in sessions] == [("sitting", 3), ("walking", 2), ("sitting", 4)]
    # Second keypoint is landmark 2 when all 33 are stored, else column 2.
    assert sessions[0].keypoints[0, 1, 0] == pytest.approx((4 if columns == 66 else 2) / 200)


def test_legacy_csv_rejects_other_shapes(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b,label\n1,2,x\n")
    with pytest.raises(ValueError, match="expected 54 or 66"):
        data.load_legacy(path)
