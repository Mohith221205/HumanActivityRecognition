# Human Activity Recognition

Recognises **standing, sitting, walking and laying** live from a webcam, and says so when it isn't sure. You can teach it new activities from the dashboard.

![Dashboard in demo mode](docs/dashboard.png)

## Quick start

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -e .

python -m har serve --demo        # try it without a camera
python -m har serve               # use the webcam
python -m har serve --video clip.mp4
```

Open http://localhost:5000. Stand far enough back that your shoulders, hips and feet are in view.

Everything runs on your computer. Recordings store body keypoints, never pictures or video.

## How it works

1. **Pose:** MediaPipe finds the body in each frame, and 15 keypoints are kept.
2. **Window:** the last 2 seconds are resampled to 15 steps per second, so camera speed doesn't matter.
3. **Normalise:** keypoints are centred on the hips and scaled by torso length, so where you stand and how far away you are don't matter.
4. **Classify:** a random forest uses pose, joint angles and movement over the window.
5. **Check:** it gives no answer if the body is out of view, the movement is unlike the training data, or confidence is below 55%.

Training and live detection share the same code for steps 2 and 3 ([har/features.py](har/features.py)).

## Results

Every recording was tested with a model that never saw it.

| Model | Held-out accuracy |
|---|---|
| Version 1: single frames, raw positions | 80% |
| **Random forest (default)** | **99.0%** |
| Logistic regression | 99.1% |
| Temporal CNN (optional, needs PyTorch) | 99.3% |

The last three are too close to rank on this much data. The random forest is the default because it needs no extra install. The version 1 figure covers `dataset.csv` only and counts frames instead of windows.

| Activity | Precision | Recall |
|---|---|---|
| Laying | 100% | 99% |
| Sitting | 100% | 100% |
| Standing | 100% | 98% |
| Walking | 97% | 100% |

- **Separate dataset:** trained only on `dataset.csv` and tested on `dataset_nowalking.csv`, the random forest scores 98.5%. That file has no walking.
- **Whole live system:** replaying held-out recordings frame by frame, it answered 94% of the time and 99.6% of its answers were right.
- **Unknown activities:** with one activity hidden from training, it rejected over 99% of laying, 89% of sitting and 81% of walking, but only 1% of standing, which looks like a pause in walking.

### Limitations

- **New people are untested.** The original recordings don't say who is in them, and it may be one person. Expect lower accuracy on others until you add more people.
- There are only 15 usable recordings, and only two of laying.
- The original recordings have no frame rate. 25 fps is assumed, and training varies the speed to compensate.
- It follows one person at a time.
- `dataset_multiclass.csv` is not used. The legs are out of view in 90% of it, and in most of the rest the person stands still although the label says walking. With it included, accuracy was 94%.

## Add your own data

This is the best way to improve it. Aim for at least five people, two or more recordings of each activity per person, and different rooms and camera angles.

1. Run `python -m har serve`, fill in **Record training data**, and press **Start recording**.
2. Or import a video of one activity: `python -m har import-video clip.mp4 --activity squatting --person sam`
3. Run `python -m har train`, then restart the dashboard.

Use the same name for the same person every time. Evaluation then tests on people the model has never seen. An activity needs two recordings (from two people, if named) before it can be tested.

Recordings are saved in `data/sessions`, which git ignores because they contain names.

## Commands

| Command | What it does |
|---|---|
| `python -m har serve` | Live dashboard |
| `python -m har train` | Evaluate, then train on everything and save |
| `python -m har evaluate` | Compare models. Add `--models temporal-cnn` after `pip install -e .[neural]` |
| `python -m har sessions` | List recordings |
| `python -m har import-video` | Add a video as a recording |

If the saved model doesn't load after a scikit-learn upgrade, run `python -m har train`.

## Development

```bash
pip install -e .[dev]
pytest
ruff check
```

| File | Role |
|---|---|
| `har/skeleton.py` | Keypoints and the visibility rule |
| `har/data.py` | Loading and saving recordings |
| `har/features.py` | Windows and features, shared by training and live |
| `har/models.py` | Classifiers and the unfamiliar-movement check |
| `har/training.py` | Held-out evaluation and training |
| `har/recognizer.py` | Live decisions |
| `har/engine.py`, `har/server.py` | Recording and the dashboard |
