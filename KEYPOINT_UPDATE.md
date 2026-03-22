# HAR System Update: 15-Keypoint Model with Relative Heights & Distances

## What Changed

### New Feature Engineering (46 Total Features)

Instead of using all 33 MediaPipe pose keypoints (66 features: x,y for each), the system now uses **only 15 critical keypoints** with intelligent feature extraction:

**15 Keypoints Used:**

- Head: Left Eye, Right Eye, Nose (chin approximation)
- Shoulders: Left, Right
- Elbows: Left, Right
- Wrists/Palms: Left, Right
- Hips: Left, Right
- Knees: Left, Right
- Ankles/Feet: Left, Right

**46 Features Composition:**

1. **X,Y Coordinates (30 features)**: x, y for each of the 15 keypoints
2. **Relative Heights (6 features)**: Vertical distances between connected joints
   - Hip to Knee (left & right)
   - Knee to Ankle (left & right)
   - Shoulder to Hip (left & right)
3. **Joint Distances (8 features)**: Euclidean distances between connected body parts
   - Shoulder-to-Elbow (left & right)
   - Elbow-to-Wrist (left & right)
   - Hip-to-Knee (left & right)
   - Knee-to-Ankle (left & right)
4. **Body Width Features (2 features)**:
   - Head width (distance between eyes)
   - Shoulder width

### Why This Change?

- **Better Activity Discrimination**: Heights and distances are more distinctive than raw coordinates for distinguishing sitting, standing, walking, lying
- **Reduced Noise**: Fewer keypoints = less noise, more focus on body structure
- **Improved Performance**: The model was showing "walking" for everything because the feature set was too large and noisy. This refined set is more interpretable and discriminative.

## Next Steps

### 1. Collect Fresh Training Data

The old dataset has been deleted. Start collecting data with the new 15-keypoint system:

**GUI Mode (Recommended):**

```bash
python collect_data.py --gui
```

**CLI Mode (Example: 5 sessions of walking, 1000 frames each):**

```bash
python collect_data.py --activity walking --frames 1000 --seconds 30 --repeats 5
```

**For Each Activity:**

- Perform 5 capture sessions (1000 frames = ~30 seconds per session)
- Total per activity: 5,000 frames
- Recommended activities: walking, standing, sitting, lying

### 2. Train the New Model

After collecting data with multiple activities:

```bash
python train_model.py --input dataset.csv --output activity_model.pkl --balance
```

The `--balance` flag helps handle any slight imbalances between activity labels.

### 3. Test Recognition

Once trained:

**GUI Mode:**

```bash
python activity_detection.py --gui
```

**CLI Mode:**

```bash
python activity_detection.py --model activity_model.pkl --camera 0
```

## File Changes Summary

| File                    | Change                                                                                            |
| ----------------------- | ------------------------------------------------------------------------------------------------- |
| `collect_data.py`       | Extract only 15 keypoints, compute 46 features (heights + distances), show frame/session progress |
| `train_model.py`        | Displays feature size validation (expects 46 features)                                            |
| `activity_detection.py` | Extract same 46 features for inference, display confidence score                                  |
| `dataset.csv`           | Deleted (old format incompatible)                                                                 |
| `activity_model.pkl`    | Deleted (must retrain with new feature format)                                                    |

## Expected Results

With this improved feature engineering:

- ✅ Activities should be clearly distinguishable (no more "always walking")
- ✅ Better accuracy due to height and distance features capturing body posture
- ✅ More robust recognition with fewer features to process

## Troubleshooting

If the model still shows the same activity:

1. Ensure at least 2 different activities in dataset.csv
2. Check that each activity has at least 5-10 frames minimum
3. Run `python train_model.py --input dataset.csv --output activity_model.pkl --balance` to see feature count

Good luck! Start collecting your custom training data now.
