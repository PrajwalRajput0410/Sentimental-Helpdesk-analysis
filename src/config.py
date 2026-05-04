import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, "data", "raw_audio")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Audio configuration
SAMPLE_RATE = 16000
N_MFCC = 40

# LSTM / sequence configuration
LSTM_MAX_TIMESTEPS = 150  # number of MFCC frames after padding/truncation

# Training configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 20

# Sentiment labels
SENTIMENT_LABELS = ["negative", "neutral", "positive"]

