# Dataset Management Tool - Usage Guide

## Overview
The `manage_dataset.py` tool lets you:
- ✅ View current dataset statistics
- ✅ Add more data to any activity (standing, walking, sitting)
- ✅ Delete unwanted data
- ✅ Retrain the model with updated data

## How to Use

### Start the Tool
```bash
python manage_dataset.py
```

You'll see an interactive menu with 6 options.

---

## Option 1: View Dataset Statistics
```
Select option (1-6): 1
```

**Shows:**
- Total number of samples
- Number of samples per activity
- Percentage breakdown

**Example output:**
```
DATASET STATISTICS
====================================================================
Total samples: 450
Total features: 54

Samples per activity:
  standing       :  150 samples ( 33.3%)
  walking        :  150 samples ( 33.3%)
  sitting        :  150 samples ( 33.3%)
```

---

## Option 2: Add New Data to Activity
```
Select option (1-6): 2
Enter activity name (standing/walking/sitting): standing
Number of repeats (default 5): 3
```

**What happens:**
1. Camera opens and waits for you to get ready
2. You perform the activity
3. **Controls:**
   - **SPACE**: Start/stop recording
   - **ESC**: Skip this repeat
   - **q**: Quit and return to menu

**Example workflow:**
```
Repeat 1/3
Get ready to perform: standing
Press SPACE to start, ESC to skip, 'q' to quit
  → Recording started
  → Recording stopped (45 frames)

Repeat 2/3
Get ready to perform: standing
Press SPACE to start, ESC to skip, 'q' to quit
  → Recording started
  → Recording stopped (43 frames)

Repeat 3/3
...

✓ Collected 130 total frames for 'standing'

Save this data? (y/n): y
Added 130 samples to existing dataset

Retrain model now? (y/n): y
Training RandomForest...
✓ Model trained and saved!
```

---

## Option 3: Delete ALL Data for Activity
```
Select option (1-6): 3
Enter activity to delete completely: standing
Are you sure? This will delete ALL data for 'standing' (y/n): y
✓ Deleted 150 samples of 'standing'
  Remaining samples: 300
```

⚠️ **Caution:** This deletes ALL samples for that activity!

---

## Option 4: Delete Specific Number of Samples
```
Select option (1-6): 4
Enter activity name: standing
Number of samples to delete: 10
Delete 10 samples from 'standing'? (y/n): y
✓ Deleted 10 samples from 'standing'
  Remaining: 140 samples of 'standing'
```

This removes the **last N samples** added to the activity.

---

## Option 5: Retrain Model
```
Select option (1-6): 5
Retrain model with current dataset? (y/n): y

Loading dataset...
Training data: 300 samples, 54 features
Activities: ['sitting' 'standing' 'walking']
Training RandomForest...
✓ Model trained and saved!
  Classes: ['sitting', 'standing', 'walking']
  Model accuracy (training): 94.67%
```

This trains a new model using all current data in `dataset.csv`.

---

## Typical Workflow

### To improve model accuracy:

1. **Check current data:**
   ```
   Option 1 → View statistics
   ```

2. **Add more data for weak activities:**
   ```
   Option 2 → Add new data → walking → 5 repeats
   ```

3. **Retrain the model:**
   ```
   Option 5 → Retrain model
   ```

4. **Test the improved model:**
   ```
   python activity_detection.py --model activity_model.pkl --camera 0
   ```

---

## Dataset File Structure

### `dataset.csv`
- **Columns:** `feature_0` to `feature_53` (54 pose features) + `activity` (label)
- **Rows:** Each row is one frame of video
- **Format:** CSV (comma-separated values)

Example:
```
feature_0,feature_1,feature_2,...,feature_53,activity
0.512,0.445,0.678,...,0.891,standing
0.523,0.443,0.681,...,0.892,standing
...
```

### `activity_model.pkl`
- **Contains:** Trained RandomForest model + LabelEncoder
- **Created by:** Option 5 (Retrain) or `train_model.py`
- **Used by:** `activity_detection.py` for predictions

---

## Tips for Best Results

### ��� Recording Tips:
- **Good lighting** - Better pose detection
- **Face camera** - Perpendicular to body
- **Full body visible** - Head to feet if possible
- **Slow movements** - Easier to detect each pose

### ��� Data Tips:
- Aim for **equal data per activity** (balanced dataset)
- Collect **100+ frames** per activity minimum
- **Vary angles & positions** - Different distances from camera
- **Multiple sessions** - Different times, lighting, clothes

### ��� Training Tips:
- **Retrain after adding data** - Model won't improve without retraining
- **Check accuracy** - Output shows training accuracy
- **Monitor detection rate** - Run activity_detection.py to test

---

## Examples

### Example 1: Add 50 more "walking" samples
```
Option 2 → Add new data
Activity: walking
Repeats: 10
[Capture 10 clips of walking]
Save data? y
Retrain model? y
```

### Example 2: Fix over-trained activity (delete extras)
```
Option 1 → Check that "sitting" has 200 samples
Option 4 → Delete 50 samples of "sitting"
Option 5 → Retrain model
```

### Example 3: Start fresh with new activity
```
Option 3 → Delete all "standing" data
Option 2 → Add new data for "standing" → 5 repeats
Option 5 → Retrain
```

---

## Commands Quick Reference

| Command | Description |
|---------|-------------|
| `python manage_dataset.py` | Start dataset manager |
| `python activity_detection.py --model activity_model.pkl --camera 0` | Test model |
| `python train_model.py` | Train model from scratch |

---

## Troubleshooting

### "No dataset found!"
- You haven't created a dataset yet
- Run `collect_data.py` first to create initial dataset

### Camera doesn't open
- Check if camera index is correct
- Only pose data collection uses camera

### Model accuracy low after retrain
- Collect more data (more variety)
- Ensure good lighting when recording
- Check data quality with Option 1

### Can't see activity predictions
- Run `activity_detection.py` to test
- Check if model file is in correct location

---

## File Structure
```
HumanActivityRecognition/
├── manage_dataset.py          ← Dataset management tool (NEW!)
├── activity_detection.py      ← Live inference
├── collect_data.py            ← Initial data collection
├── train_model.py             ← Model training
├── dataset.csv                ← Training data (editable through tool)
└── activity_model.pkl         ← Trained model (auto-updated)
```

---

Enjoy managing your dataset! ���
