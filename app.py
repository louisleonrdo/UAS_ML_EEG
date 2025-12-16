import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
import os
from pathlib import Path

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="EEG BCI Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ CUSTOM CSS ============
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .main-header {
        font-family: 'Sora', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff, #7b2cbf, #ff006e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-family: 'Space Mono', monospace;
        color: #888;
        text-align: center;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: rgba(0, 212, 255, 0.5);
        box-shadow: 0 0 30px rgba(0, 212, 255, 0.1);
    }
    
    .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 2.5rem;
        font-weight: 700;
        color: #00d4ff;
    }
    
    .metric-label {
        font-family: 'Sora', sans-serif;
        color: #666;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .left-hand { color: #00d4ff !important; }
    .right-hand { color: #ff006e !important; }
    
    .stSidebar { background: rgba(10, 10, 15, 0.95); }
    
    .prediction-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        font-size: 0.9rem;
        margin: 0.25rem;
    }
    
    .badge-left {
        background: linear-gradient(135deg, #00d4ff22, #00d4ff11);
        border: 1px solid #00d4ff;
        color: #00d4ff;
    }
    
    .badge-right {
        background: linear-gradient(135deg, #ff006e22, #ff006e11);
        border: 1px solid #ff006e;
        color: #ff006e;
    }
    
    .model-info {
        background: rgba(0, 212, 255, 0.1);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 8px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    
    .preprocessor-info {
        background: rgba(0, 255, 136, 0.1);
        border: 1px solid rgba(0, 255, 136, 0.3);
        border-radius: 8px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ============ MODEL DEFINITIONS ============

class PureCNN_BCI_Optimized(nn.Module):
    def __init__(self, chans, samples, n_classes=2, dropout=0.5):
        super().__init__()

        self.temporal = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(40)
        )

        self.spatial = nn.Sequential(
            nn.Conv2d(40, 40, (chans, 1), groups=40, bias=False),
            nn.BatchNorm2d(40),
            nn.ELU()
        )

        self.pool1 = nn.Sequential(
            nn.AvgPool2d((1, 75), stride=(1, 15)),
            nn.Dropout(dropout)
        )

        self.separable = nn.Sequential(
            nn.Conv2d(40, 80, (1, 15), padding=(0, 7), groups=40, bias=False),
            nn.BatchNorm2d(80),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout)
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(80, n_classes)

    def forward(self, x):
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.pool1(x)
        x = self.separable(x)
        x = self.gap(x)
        return self.fc(x.flatten(1))


class EEGNet(nn.Module):
    def __init__(self, chans=22, samples=1000, n_classes=2, dropout=0.5, F1=8, D=2, F2=16):
        super().__init__()
        
        self.F1 = F1
        self.D = D
        self.F2 = F2
        
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1)
        )
        
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout)
        )
        
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout)
        )
        
        self._classifier_input = self._get_classifier_input(chans, samples)
        self.classifier = nn.Linear(self._classifier_input, n_classes)
    
    def _get_classifier_input(self, chans, samples):
        with torch.no_grad():
            x = torch.zeros(1, 1, chans, samples)
            x = self.firstconv(x)
            x = self.depthwise(x)
            x = self.separable(x)
            return x.view(1, -1).size(1)
    
    def forward(self, x):
        x = self.firstconv(x)
        x = self.depthwise(x)
        x = self.separable(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ============ MODEL CONFIGURATIONS ============
MODEL_CONFIGS = {
    "purecnn": {
        "class": PureCNN_BCI_Optimized,
        "preprocessor": "preprocessor/purecnn_preprocessed.npz",
        "params": {"n_classes": 2, "dropout": 0.5},
        "description": "Pure CNN with depthwise separable convolutions"
    },
    "eegnet": {
        "class": EEGNet,
        "preprocessor": "preprocessor/eeg_preprocessed.npz",
        "params": {"n_classes": 2, "dropout": 0.5, "F1": 8, "D": 2, "F2": 16},
        "description": "EEGNet with temporal and spatial filtering"
    }
}


def get_model_type(model_name):
    """Determine model type from filename"""
    model_name_lower = model_name.lower()
    if "eegnet" in model_name_lower:
        return "eegnet"
    else:
        return "purecnn"


# ============ PREPROCESSING FUNCTIONS ============

def bandpass_filter(data, fs, low, high, order=4):
    """Bandpass filter"""
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, data, axis=0)


def normalize_eeg(X):
    """Normalize EEG - per epoch per channel"""
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - mean) / std


@st.cache_data
def load_preprocessor_config(npz_path):
    """Load preprocessor config from .npz file"""
    if not os.path.exists(npz_path):
        return None
    
    data = np.load(npz_path, allow_pickle=True)
    
    config = {}
    
    # Helper to extract scalar values
    def get_value(arr):
        if isinstance(arr, np.ndarray):
            if arr.ndim == 0:
                return arr.item()
            return arr.tolist()
        return arr
    
    # Channels
    if 'channels' in data:
        config['channels'] = get_value(data['channels'])
    
    # Sampling frequency
    if 'fs' in data:
        config['fs'] = get_value(data['fs'])
    else:
        config['fs'] = 100
    
    # Band filter
    if 'band' in data:
        config['band'] = get_value(data['band'])
    else:
        config['band'] = [8, 30]
    
    # Time window
    config['tmin'] = get_value(data['tmin']) if 'tmin' in data else 0.5
    config['tmax'] = get_value(data['tmax']) if 'tmax' in data else 3.5
    
    # Input shape
    if 'input_shape' in data:
        config['input_shape'] = get_value(data['input_shape'])
    
    # Val accuracy
    if 'val_acc' in data:
        config['val_acc'] = get_value(data['val_acc'])
    
    return config


@st.cache_data
def load_eval_file(file_content, preprocessor_config, window_step=0.5):
    """Load and preprocess EEG evaluation file using preprocessor config"""
    import tempfile
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mat') as tmp:
        tmp.write(file_content)
        tmp_path = tmp.name
    
    try:
        mat = loadmat(tmp_path, struct_as_record=False, squeeze_me=True)
    finally:
        os.unlink(tmp_path)
    
    # Load data
    cnt = mat["cnt"].astype(np.float32) * 0.1
    nfo = mat["nfo"]
    fs = int(nfo.fs)
    
    # Get channel names from file
    clab = nfo.clab
    if isinstance(clab, np.ndarray):
        clab = [str(c).strip() for c in clab]
    
    # Get preprocessing params from config
    selected_channels = preprocessor_config.get('channels', clab)
    band = preprocessor_config.get('band', [8, 30])
    tmin = preprocessor_config.get('tmin', 0.5)
    tmax = preprocessor_config.get('tmax', 3.5)
    
    # Select channels in order
    ch_indices = []
    selected_clab = []
    for ch in selected_channels:
        if ch in clab:
            ch_indices.append(clab.index(ch))
            selected_clab.append(ch)
    
    if not ch_indices:
        raise ValueError(f"No matching channels found. Required: {selected_channels}, Available: {clab}")
    
    cnt = cnt[:, ch_indices]
    
    # Bandpass filter
    cnt_filtered = bandpass_filter(cnt, fs, band[0], band[1])
    
    # Create epochs
    epoch_samples = int((tmax - tmin) * fs)
    step_samples = int(window_step * fs)
    
    epochs = []
    epoch_times = []
    
    n_samples = cnt_filtered.shape[0]
    start = 0
    
    while start + epoch_samples <= n_samples:
        epoch = cnt_filtered[start:start + epoch_samples, :].T
        epochs.append(epoch)
        epoch_times.append(start / fs)
        start += step_samples
    
    X = np.array(epochs)
    
    # Normalize
    X = normalize_eeg(X)
    
    return X, np.array(epoch_times), fs, selected_clab, cnt_filtered, preprocessor_config


def get_available_models(models_dir="models"):
    """Get list of available model files"""
    models_path = Path(models_dir)
    if not models_path.exists():
        models_path.mkdir(parents=True, exist_ok=True)
        return []
    
    model_files = list(models_path.glob("*.pth")) + list(models_path.glob("*.pt"))
    return [f.name for f in model_files]


@st.cache_resource
def load_model(model_path, model_type, chans, samples):
    """Load PyTorch model based on type"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    config = MODEL_CONFIGS[model_type]
    model_class = config["class"]
    params = config["params"].copy()
    params["chans"] = chans
    params["samples"] = samples
    
    model = model_class(**params).to(device)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Check if it's a direct state_dict or contains metadata
            if any(key in checkpoint for key in ['val_acc', 'channels', 'fs', 'input_shape']):
                # Has metadata, find the state_dict
                state_dict = {k: v for k, v in checkpoint.items() 
                             if isinstance(v, torch.Tensor) or k == 'model_state_dict'}
                if 'model_state_dict' in state_dict:
                    state_dict = state_dict['model_state_dict']
            else:
                state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict)
    model.eval()
    
    return model, device


# ============ VISUALIZATION FUNCTIONS ============

def create_prediction_timeline(epoch_times, predictions, probabilities):
    fig, ax = plt.subplots(figsize=(14, 3))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')
    
    colors = ['#00d4ff' if p == 0 else '#ff006e' for p in predictions]
    ax.bar(epoch_times, [1]*len(predictions), color=colors, width=0.4, alpha=0.8)
    
    ax.set_xlabel('Time (s)', color='#888', fontsize=10)
    ax.set_ylabel('Prediction', color='#888', fontsize=10)
    ax.set_title('Prediction Timeline', color='white', fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.tick_params(colors='#666')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.1, color='#333')
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#00d4ff', alpha=0.8, label='Left Hand'),
        Patch(facecolor='#ff006e', alpha=0.8, label='FOOT')
    ]
    ax.legend(handles=legend_elements, loc='upper right', 
              facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    
    plt.tight_layout()
    return fig


def create_probability_plot(epoch_times, probabilities):
    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')
    
    ax.fill_between(epoch_times, probabilities[:, 0], alpha=0.4, color='#00d4ff', label='P(Left Hand)')
    ax.fill_between(epoch_times, probabilities[:, 1], alpha=0.4, color='#ff006e', label='P(FOOT)')
    ax.plot(epoch_times, probabilities[:, 0], '#00d4ff', linewidth=2)
    ax.plot(epoch_times, probabilities[:, 1], '#ff006e', linewidth=2)
    ax.axhline(y=0.5, color='#666', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Time (s)', color='#888', fontsize=10)
    ax.set_ylabel('Probability', color='#888', fontsize=10)
    ax.set_title('Classification Probability Over Time', color='white', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.tick_params(colors='#666')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.1, color='#333')
    ax.legend(loc='upper right', facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    
    plt.tight_layout()
    return fig


def create_eeg_plot(cnt_raw, fs, channel_names, epoch_times, predictions):
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')
    
    time_axis = np.arange(cnt_raw.shape[0]) / fs
    
    c3_idx = channel_names.index('C3') if 'C3' in channel_names else 0
    c4_idx = channel_names.index('C4') if 'C4' in channel_names else min(1, len(channel_names)-1)
    
    ax.plot(time_axis, cnt_raw[:, c3_idx], '#00d4ff', alpha=0.7, linewidth=0.5, label=channel_names[c3_idx])
    ax.plot(time_axis, cnt_raw[:, c4_idx] + 50, '#ff006e', alpha=0.7, linewidth=0.5, label=f'{channel_names[c4_idx]} (+50 offset)')
    
    for t, pred in zip(epoch_times, predictions):
        color = '#00d4ff' if pred == 0 else '#ff006e'
        ax.axvspan(t, t + 3.0, alpha=0.05, color=color)
    
    ax.set_xlabel('Time (s)', color='#888', fontsize=10)
    ax.set_ylabel('Amplitude (μV)', color='#888', fontsize=10)
    ax.set_title('Raw EEG Signal with Classification Regions', color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='#666')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.1, color='#333')
    ax.legend(loc='upper right', facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    
    plt.tight_layout()
    return fig


def create_confidence_plot(epoch_times, predictions, probabilities):
    fig, ax = plt.subplots(figsize=(14, 3))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')
    
    confidence = np.max(probabilities, axis=1)
    colors = ['#00d4ff' if p == 0 else '#ff006e' for p in predictions]
    
    ax.bar(epoch_times, confidence, color=colors, width=0.4, alpha=0.8)
    ax.axhline(y=0.5, color='#666', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(y=0.7, color='#ffd700', linestyle=':', linewidth=1, alpha=0.7, label='High confidence (0.7)')
    
    ax.set_xlabel('Time (s)', color='#888', fontsize=10)
    ax.set_ylabel('Confidence', color='#888', fontsize=10)
    ax.set_title('Prediction Confidence per Epoch', color='white', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.tick_params(colors='#666')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.1, color='#333')
    ax.legend(loc='upper right', facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    
    plt.tight_layout()
    return fig


def create_sample_epochs_plot(X_eval, predictions, probabilities, tmin, tmax):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.patch.set_facecolor('#0a0a0f')
    fig.suptitle('Sample EEG Epochs with Predictions', fontsize=14, color='white', fontweight='bold')
    
    left_indices = np.where(predictions == 0)[0][:4]
    right_indices = np.where(predictions == 1)[0][:4]
    
    time_epoch = np.linspace(tmin, tmax, X_eval.shape[2])
    
    for i in range(4):
        if i < len(left_indices):
            idx = left_indices[i]
            ax = axes[0, i]
            ax.set_facecolor('#0a0a0f')
            for ch in range(min(X_eval.shape[1], 7)):
                ax.plot(time_epoch, X_eval[idx, ch, :], alpha=0.7, linewidth=0.8)
            ax.set_title(f'Epoch {idx}\nLeft Hand\nConf: {probabilities[idx, 0]:.1%}', 
                        fontsize=9, color='#00d4ff')
            ax.tick_params(colors='#666', labelsize=8)
            for spine in ['bottom', 'left']:
                ax.spines[spine].set_color('#333')
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)
            ax.grid(True, alpha=0.1, color='#333')
        else:
            axes[0, i].set_visible(False)
    
    for i in range(4):
        if i < len(right_indices):
            idx = right_indices[i]
            ax = axes[1, i]
            ax.set_facecolor('#0a0a0f')
            for ch in range(min(X_eval.shape[1], 7)):
                ax.plot(time_epoch, X_eval[idx, ch, :], alpha=0.7, linewidth=0.8)
            ax.set_title(f'Epoch {idx}\nFOOT\nConf: {probabilities[idx, 1]:.1%}', 
                        fontsize=9, color='#ff006e')
            ax.tick_params(colors='#666', labelsize=8)
            for spine in ['bottom', 'left']:
                ax.spines[spine].set_color('#333')
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)
            ax.grid(True, alpha=0.1, color='#333')
        else:
            axes[1, i].set_visible(False)
    
    plt.tight_layout()
    return fig


# ============ MAIN APP ============
def main():
    st.markdown('<h1 class="main-header">🧠 EEG BCI Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Motor Imagery Classification using Deep Learning</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.markdown("---")
        
        # Model selection
        models_dir = "models"
        available_models = get_available_models(models_dir)
        
        if not available_models:
            st.warning("⚠️ No models found in 'models/' folder")
            st.info("Please add .pth or .pt model files")
            selected_model = None
            model_type = None
            preprocessor_config = None
        else:
            selected_model = st.selectbox("🔮 Select Model", available_models)
            model_type = get_model_type(selected_model)
            
            # Get model config
            model_config = MODEL_CONFIGS[model_type]
            preprocessor_path = model_config['preprocessor']
            
            # Show model info
            st.markdown(f"""
            <div class="model-info">
            🏷️ <b>Model Type:</b> {model_type.upper()}<br>
            📝 {model_config['description']}
            </div>
            """, unsafe_allow_html=True)
            
            # Load preprocessor
            preprocessor_config = load_preprocessor_config(preprocessor_path)
            
            if preprocessor_config:
                channels = preprocessor_config.get('channels', [])
                n_channels = len(channels) if isinstance(channels, list) else 0
                val_acc = preprocessor_config.get('val_acc', 'N/A')
                if isinstance(val_acc, float):
                    val_acc = f"{val_acc:.2%}"
                
                st.markdown(f"""
                <div class="preprocessor-info">
                ✅ <b>Preprocessor loaded</b><br>
                📡 Channels: {n_channels}<br>
                🎯 Val Acc: {val_acc}<br>
                🎵 Band: {preprocessor_config.get('band', [8, 30])} Hz<br>
                ⏱️ Window: {preprocessor_config.get('tmin', 0.5)}-{preprocessor_config.get('tmax', 3.5)}s
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"❌ Preprocessor not found: {preprocessor_path}")
                st.info("Please ensure the .npz file exists in the preprocessor folder")
        
        st.markdown("---")
        st.markdown("### 📊 Parameters")
        
        window_step = st.slider("Window Step (s)", 0.1, 1.0, 0.5, 0.1, 
                                help="Sliding window step for epoch extraction")
        
        st.markdown("---")
        st.markdown("### 📁 Upload Data")
        uploaded_file = st.file_uploader("Upload .mat file", type=["mat"])
    
    # Main content
    if uploaded_file is not None and selected_model is not None and preprocessor_config is not None:
        try:
            with st.spinner("🔄 Loading data and model..."):
                file_content = uploaded_file.read()
                
                # Load data using preprocessor config
                X_eval, epoch_times, fs, channel_names, cnt_raw, preproc = load_eval_file(
                    file_content,
                    preprocessor_config,
                    window_step
                )
                
                # Load model
                model_path = os.path.join(models_dir, selected_model)
                model, device = load_model(
                    model_path,
                    model_type,
                    chans=len(channel_names),
                    samples=X_eval.shape[2]
                )
            
            # Display info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Sampling Rate", f"{fs} Hz")
            with col2:
                st.metric("Channels", len(channel_names))
            with col3:
                st.metric("Epochs", len(epoch_times))
            with col4:
                st.metric("Duration", f"{cnt_raw.shape[0]/fs:.1f}s")
            
            # Show channels used
            with st.expander("📡 Channels Used"):
                st.write(", ".join(channel_names))
            
            st.markdown("---")
            
            # Run inference
            with st.spinner("🧠 Running inference..."):
                X_tensor = torch.tensor(X_eval, dtype=torch.float32).unsqueeze(1).to(device)
                
                with torch.no_grad():
                    outputs = model(X_tensor)
                    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
                    predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            
            # Results
            st.markdown("## 📊 Prediction Results")
            
            left_count = (predictions == 0).sum()
            right_count = (predictions == 1).sum()
            confidence = np.max(probabilities, axis=1)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Left Hand</div>
                    <div class="metric-value left-hand">{left_count}</div>
                    <div style="color:#666">{left_count/len(predictions)*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">FOOT</div>
                    <div class="metric-value right-hand">{right_count}</div>
                    <div style="color:#666">{right_count/len(predictions)*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Avg Confidence</div>
                    <div class="metric-value" style="color:#ffd700">{confidence.mean()*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                high_conf = (confidence > 0.7).sum()
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">High Confidence</div>
                    <div class="metric-value" style="color:#00ff88">{high_conf}</div>
                    <div style="color:#666">epochs > 70%</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("## 📈 Visualizations")
            
            tmin = preprocessor_config.get('tmin', 0.5)
            tmax = preprocessor_config.get('tmax', 3.5)
            
            tab1, tab2, tab4, tab5 = st.tabs([
                "📊 Timeline", "📉 Probability", "🎯 Confidence", "🔬 Sample Epochs"
            ])
            
            with tab1:
                fig = create_prediction_timeline(epoch_times, predictions, probabilities)
                st.pyplot(fig)
                plt.close()
            
            with tab2:
                fig = create_probability_plot(epoch_times, probabilities)
                st.pyplot(fig)
                plt.close()
            
            # with tab3:
            #     fig = create_eeg_plot(cnt_raw, fs, channel_names, epoch_times, predictions)
            #     st.pyplot(fig)
            #     plt.close()
            
            with tab4:
                fig = create_confidence_plot(epoch_times, predictions, probabilities)
                st.pyplot(fig)
                plt.close()
            
            with tab5:
                fig = create_sample_epochs_plot(X_eval, predictions, probabilities, tmin, tmax)
                st.pyplot(fig)
                plt.close()
            
            st.markdown("---")
            
            # Detailed predictions
            with st.expander("📋 Detailed Predictions"):
                import pandas as pd
                
                df = pd.DataFrame({
                    'Epoch': range(len(predictions)),
                    'Time (s)': epoch_times,
                    'Prediction': ['Left Hand' if p == 0 else 'FOOT' for p in predictions],
                    'P(Left)': probabilities[:, 0],
                    'P(Right)': probabilities[:, 1],
                    'Confidence': confidence
                })
                
                st.dataframe(df.style.background_gradient(subset=['Confidence'], cmap='YlGn'), use_container_width=True)
                
                csv = df.to_csv(index=False)
                st.download_button("📥 Download Results (CSV)", csv, "predictions.csv", "text/csv")
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)
    
    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem;">
            <div style="font-size: 5rem; margin-bottom: 1rem;">🧠</div>
            <h2 style="color: #888; font-family: 'Sora', sans-serif;">Welcome to EEG BCI Predictor</h2>
            <p style="color: #666; max-width: 600px; margin: 0 auto;">
                Upload a BCI Competition IV dataset (.mat file) and select a trained model 
                to visualize motor imagery classification predictions.
            </p>
            <div style="margin-top: 2rem;">
                <span class="prediction-badge badge-left">Left Hand ✋</span>
                <span class="prediction-badge badge-right">FOOT 🤚</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📖 How to Use"):
            st.markdown("""
            1. **Add Models**: Place trained `.pth` files in the `models/` folder
            2. **Add Preprocessors**: Place corresponding `.npz` files in `preprocessor/` folder
            3. **Select Model**: Choose a model from the sidebar dropdown
            4. **Upload Data**: Upload a `.mat` file from BCI Competition IV dataset
            5. **View Results**: Explore predictions and visualizations
            """)
        
        with st.expander("📁 Required Folder Structure"):
            st.code("""
eeg_bci_app/
├── app.py
├── models/
│   ├── purecnn_best.pth
│   └── eegnet_bciciv_best.pth
├── preprocessor/
│   ├── purecnn_preprocessed.npz
│   └── eegnet_preprocessed.npz
└── requirements.txt
            """)
        
        with st.expander("📦 Preprocessor NPZ Format"):
            st.markdown("""
            Each `.npz` file should contain:
            - `channels`: List of channel names (e.g., ['C3', 'Cz', 'C4', ...])
            - `fs`: Sampling frequency (e.g., 100)
            - `band`: Bandpass filter range (e.g., [8, 30])
            - `tmin`: Epoch start time (e.g., 0.5)
            - `tmax`: Epoch end time (e.g., 3.5)
            - `val_acc`: (optional) Validation accuracy
            - `input_shape`: (optional) Expected input shape
            """)
            
            st.code("""
# Example: Create preprocessor .npz file
import numpy as np

np.savez('preprocessor/purecnn_preprocessed.npz',
    channels=['C3', 'Cz', 'C4', 'FC3', 'FC4', 'CP3', 'CP4'],
    fs=100,
    band=[8, 30],
    tmin=0.5,
    tmax=3.5,
    val_acc=0.75
)
            """, language='python')


if __name__ == "__main__":
    main()