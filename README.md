# 🧠 EEG BCI Predictor

Streamlit application for visualizing EEG Motor Imagery classification predictions using deep learning models.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)

## Features

- 🔮 **Model Selection**: Load and switch between multiple trained models
- 📊 **Interactive Visualizations**: Timeline, probability curves, EEG signals, confidence plots
- ⚙️ **Configurable Parameters**: Adjust time windows, frequency bands, and channels
- 📥 **Export Results**: Download predictions as CSV
- 🎨 **Modern UI**: Dark theme with cyberpunk-inspired design

## Installation

```bash
# Clone or download this folder
cd eeg_bci_app

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Usage

### 1. Add Models

Place your trained PyTorch model files (`.pth` or `.pt`) in the `models/` folder:

```
eeg_bci_app/
├── app.py
├── models/
│   ├── purecnn.pth        # Your trained model
│   └── eegnet.pth         # Another model
└── requirements.txt
```

### 2. Prepare Data

The app expects BCI Competition IV Dataset 1 format (`.mat` files):
- Contains `cnt` (continuous EEG data)
- Contains `nfo` structure with `fs` (sampling rate) and `clab` (channel labels)

### 3. Run Predictions

1. Launch the app: `streamlit run app.py`
2. Select a model from the sidebar
3. Configure EEG parameters (optional)
4. Upload your `.mat` file
5. View results and visualizations

## Model Architecture

The default model architecture (`PureCNN_BCI_Optimized`) expects:
- **Input**: `(batch, 1, channels, samples)` - e.g., `(N, 1, 7, 300)`
- **Output**: `(batch, 2)` - probabilities for Left/Right hand
- **Channels**: 7 (C3, Cz, C4, FC3, FC4, CP3, CP4)
- **Samples**: 300 (3 seconds @ 100Hz after preprocessing)

### Custom Models

To use a different architecture, modify the `PureCNN_BCI_Optimized` class in `app.py` or create your own model class.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| T-min | 0.5s | Start time of epoch |
| T-max | 3.5s | End time of epoch |
| Window Step | 0.5s | Sliding window step |
| Band Low | 8 Hz | Low frequency cutoff |
| Band High | 30 Hz | High frequency cutoff |
| Channels | C3, Cz, C4, FC3, FC4, CP3, CP4 | Selected EEG channels |

## Visualizations

1. **Timeline**: Bar chart showing predictions over time
2. **Probability**: Continuous probability curves for each class
3. **EEG Signal**: Raw filtered EEG with classification regions
4. **Confidence**: Confidence level per epoch
5. **Sample Epochs**: Example epochs for each class

## File Structure

```
eeg_bci_app/
├── app.py              # Main Streamlit application
├── models/             # Folder for trained models
│   └── .gitkeep
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## License

MIT License
