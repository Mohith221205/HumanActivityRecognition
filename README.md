# Human Activity Recognition (HAR)

## Overview
This mini project trains a human activity recognition model from pose data and runs inference on live webcam video using MediaPipe.

- `train_model.py`: trains a Random Forest classifier and saves checkpoint to a pickle file.
- `activity_detection.py`: runs real-time pose detection + model inference on webcam.
- `dataset.csv`: training dataset (features + label last column).

## Installation

1. Create a Python environment:
```bash
python -m venv venv
source venv/Scripts/activate   # Windows
# or `source venv/bin/activate` on macOS/Linux
```

2. Install dependencies:
```bash
pip install -U pip
pip install numpy pandas scikit-learn opencv-python mediapipe
```

## Training

### CLI immediate training
```bash
python train_model.py --input dataset.csv --output activity_model.pkl --test-size 0.2 --random-state 42
```

### CLI timed training
```bash
python train_model.py --duration 30 --input dataset.csv --output activity_model.pkl --test-size 0.2 --random-state 42
```

### Class balancing
```bash
python train_model.py --balance --duration 30 --input dataset.csv --output activity_model.pkl
```

### GUI mode (click Start + duration)
```bash
python train_model.py --gui
```

## Real-time inference

```bash
python activity_detection.py --model activity_model.pkl --camera 0
```

### Fixed Mediapipe compatibility
- Supports both old (`mediapipe.solutions.pose`) and new (
  `mediapipe.tasks.python.vision`) API versions.
- If package version mismatches, uninstall/install latest:
  `pip install --upgrade mediapipe`

## Dataset advice (realistic multi-activity)

- Ensure `dataset.csv` has at least 2 plus activities in the label column.
- Include balanced samples for each activity (walk, run, sit, etc.).
- For class imbalance, use `--balance`.

## Live capture + training system

### CLI capture with 5 repeats (1000 frames each)
```bash
python collect_data.py --activity sitting --output dataset.csv --frames 1000 --seconds 30 --repeats 5 --delete-existing
python collect_data.py --activity standing --output dataset.csv --frames 1000 --seconds 30 --repeats 5
python collect_data.py --activity walking --output dataset.csv --frames 1000 --seconds 30 --repeats 5
```

### GUI capture mode
```bash
python collect_data.py --gui
```

- Set activity and output file.
- Set "Frames" to 1000 and "Seconds" to 30.
- Set "Repeats" to 5.
- Check "Clear existing output" for first run.
- Click Start Capture.

### Then retrain
```bash
python train_model.py --balance --input dataset.csv --output activity_model.pkl --test-size 0.2 --random-state 42
```

## Troubleshooting

- `ModuleNotFoundError: No module named 'mediapipe.tasks'` means your mediapipe version is old; run:
  `pip install --upgrade mediapipe`
- If model file missing: run training first.
- If a single label is present, `train_model.py` now fails and prompts for multi-class data.
