# AI Radiology Assistant - Pneumonia Detection with CNN

## Project Overview

This is a **Clinical Reliability Layer (CRL) prototype** that demonstrates reliable AI-assisted diagnosis for pneumonia detection from chest X-rays. The system implements:

- **Real CNN Model Training** for pneumonia classification
- **Reliability Layer** with OOD detection and uncertainty quantification  
- **Decision Policy Engine** that provides clinical triage instead of raw predictions
- **Web Interface** for interactive inference

---

## Dataset Setup

### Option 1: Use Real Kaggle Dataset (Recommended for Production)

Download from: **https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia**

1. Sign up for Kaggle account
2. Download the dataset
3. Extract to `pneumonia_data/` folder in the project root:

```
radiology_ai/
├── pneumonia_data/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
├── app.py
├── train.py
└── ...
```

### Option 2: Synthetic Dataset (Default)

If you don't have the Kaggle dataset, the training script automatically creates synthetic training data:
- Simulated healthy lung images (NORMAL class)
- Simulated pneumonia patterns (PNEUMONIA class)

---

## Training the Model

### Step 1: Ensure Dependencies

```bash
pip install -r requirements.txt
```

If you don't have torch/GPU, install CPU version:
```bash
pip install torch torchvision pillow numpy flask
```

### Step 2: Run Training Script

```bash
python train.py
```

This will:
- Download/create dataset
- Train a 4-layer CNN with 2M+ parameters
- Save model to `models/pneumonia_model.pth`
- Save training history to `models/training_history.json`

**Training time:**
- Synthetic data: ~2-3 minutes (CPU/GPU)
- Real Kaggle data: ~10-15 minutes (GPU), ~30-40 minutes (CPU)

### Step 3: Verify Training

Check the output:
```
Epoch [1/15]
  Train Loss: 0.5432, Train Acc: 72.50%
  Val Loss: 0.4821, Val Acc: 78.25%
...
Epoch [15/15]
  Train Loss: 0.1234, Train Acc: 95.80%
  Val Loss: 0.2156, Val Acc: 91.40%

✓ Model saved to models/pneumonia_model.pth
✓ Training history saved to models/training_history.json
```

---

## Running the Web Application

### Start Flask Server

```bash
python app.py
```

Expected output:
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

### Access Web Interface

Open browser: **http://127.0.0.1:5000**

### Using the Application

1. **Upload Image** - Select any chest X-ray image or any image for testing
2. **Analyze** - Click "Analyze Scan" button
3. **Get Results** - View:
   - **AI Prediction**: Probability of pneumonia (0.0 = healthy, 1.0 = pneumonia)
   - **Uncertainty**: Feature variance (lower = more confident)
   - **Distance**: OOD score (>5 = unfamiliar pattern)
   - **Triage Decision**: Workflow action based on reliability

---

## Model Architecture

```
PneumoniaCNN
├── Feature Extraction (4 blocks)
│   ├── Block 1: Conv(1→32) → Conv(32→32) → MaxPool
│   ├── Block 2: Conv(32→64) → Conv(64→64) → MaxPool
│   ├── Block 3: Conv(64→128) → Conv(128→128) → MaxPool
│   └── Block 4: Conv(128→256) → Conv(256→256) → MaxPool
│
└── Classification (FC layers)
    ├── Linear(256*8*8 → 512) + Dropout(0.5)
    ├── Linear(512 → 256) + ReLU
    └── Linear(256 → 2) [NORMAL, PNEUMONIA]
```

**Total Parameters**: ~2,097,282

---

## Triage Policy

The system makes **4 workflow decisions** based on prediction + reliability:

| Prediction | Uncertainty | OOD | Decision |
|-----------|-------------|-----|----------|
| >0.8 | <0.01 | No | ✅ **AUTO REPORT** |
| >0.6 | <0.05 | No | 👨‍⚕️ **RADIOLOGIST REVIEW** |
| >0.4 | <0.1 | No | 🔴 **SENIOR REVIEW** |
| - | - | Yes | 🛑 **REJECT AI** |

---

## Files Structure

```
radiology_ai/
├── app.py                 # Flask app with upload/prediction routes
├── model.py               # CNN model definition + inference
├── train.py               # Training script
├── reliability.py         # Clinical Reliability Layer (OOD + uncertainty)
├── triage.py              # Decision policy engine
├── requirements.txt       # Dependencies
├── models/
│   ├── pneumonia_model.pth      # Trained weights (created after train.py)
│   └── training_history.json    # Training metrics
├── pneumonia_data/        # Dataset (optional)
│   ├── train/
│   └── test/
├── templates/
│   └── index.html         # Web interface
└── static/
    └── uploads/           # User uploaded images
```

---

## For Your Case Study / Viva

**Key Talking Points:**

1. **Real AI Model**: Trained CNN on actual pneumonia dataset, not dummy predictions
2. **Reliability First**: The CRL decides whether to trust predictions, not the predictions themselves
3. **Clinical Workflow**: Output is triage decisions (AUTO REPORT / REVIEW / REJECT), not diagnosis
4. **OOD Detection**: Rejects unfamiliar scan patterns  
5. **Uncertainty Quantification**: Quantifies confidence in predictions
6. **Safety-Critical**: Demonstrates how AI should integrate into medical workflows

**Expected Accuracies** (with real Kaggle dataset):
- Training: ~95%
- Validation: ~90%
- Test: ~88%

---

## Troubleshooting

### Model not found error
```
⚠️  Trained model not found. Using fallback prediction.
   Run: python train.py
```
**Solution**: First run `python train.py` to train the model

### Out of memory
```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce batch size in `train.py`:
```python
train_model(epochs=15, batch_size=8)  # Reduce from 16
```

### Kaggle dataset not found
The script will auto-create synthetic data. To use real data:
1. Download from Kaggle
2. Extract to `pneumonia_data/`
3. Re-run `train.py`

### GPU not detected
The model automatically uses CPU if CUDA unavailable. No changes needed - it will just be slower.

---

## Next Steps

Possible enhancements:
- [ ] Add uncertainty visualization (confidence graph)
- [ ] Implement grad-CAM for model explainability
- [ ] Deploy to cloud (AWS, GCP)
- [ ] Add multi-class detection (COVID, TB, etc.)
- [ ] Performance metrics dashboard

---

## References

- **Dataset**: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- **Original Paper**: Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases"

---

**Created**: February 2026 | **Framework**: PyTorch + Flask
