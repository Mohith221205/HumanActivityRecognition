# Human Activity Recognition from Pose Data

Recognises standing, sitting, walking and laying from a live webcam, using MediaPipe pose landmarks and a Random Forest classifier.

## How it works
1. MediaPipe finds body landmarks in each frame.
2. 54 pose features are computed from 15 keypoints: positions, limb lengths, body proportions, knee bend and symmetry.
3. 4 motion features are computed from hip movement over the last 5 frames.
4. A Random Forest predicts the activity from all 58 features.

`motion_features.py` is shared by training and live detection, so the model sees the same features in both.

## Results
34,368 frames from 11 continuous recordings. Each recording was tested using a model trained only on the others.

| Features | Held-out accuracy |
|---|---|
| Pose only (54) | 76.5% |
| Pose + motion (58) | **80.2%** |

With all 58 features:

| Activity | Precision | Recall |
|---|---|---|
| Sitting | 0.98 | 0.92 |
| Standing | 0.82 | 0.73 |
| Walking | 0.70 | 0.81 |

Most errors are between standing and walking.

**Why not 99%?** A random split of these frames scores 99.97%, but neighbouring video frames are nearly identical, so the model is tested on near-copies of its training data. Holding out whole recordings shows how it handles a new one.

**Limitations:** laying has only one recording, so it couldn't be tested this way. The dataset also doesn't record who appears in each recording, so accuracy on new people is unknown.

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

## Usage
```bash
# Live detection (Esc to quit)
python activity_detection.py --model activity_model.pkl --camera 0

# Record more data
python collect_data.py --activity sitting --output dataset.csv --frames 1000 --seconds 30

# Evaluate on held-out recordings, then train on everything
python retrain_with_motion.py

# Tests
python -m unittest test_motion_features
```

`collect_data.py --gui` opens a recording window. Frames must stay in the order they were recorded, because motion is calculated from consecutive rows.
