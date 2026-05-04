from typing import List, Tuple

import librosa
import numpy as np

from .config import N_MFCC, SAMPLE_RATE, LSTM_MAX_TIMESTEPS
from .data_utils import load_audio_file


def extract_handcrafted_features(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract hand-crafted audio features for traditional ML:
    - MFCC (mean, std)
    - Chroma STFT (mean, std)
    - Spectral contrast (mean, std)
    - Mel spectrogram (mean, std)
    """
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=signal, sr=sr)
    spec_contrast = librosa.feature.spectral_contrast(y=signal, sr=sr)
    mel = librosa.feature.melspectrogram(y=signal, sr=sr)

    def _stat_features(feat: np.ndarray) -> np.ndarray:
        return np.concatenate([np.mean(feat, axis=1), np.std(feat, axis=1)])

    features = np.concatenate(
        [
            _stat_features(mfcc),
            _stat_features(chroma),
            _stat_features(spec_contrast),
            _stat_features(mel),
        ]
    )
    return features


def extract_mfcc_sequence(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract MFCC sequence for LSTM model.
    Returns array of shape (timesteps, N_MFCC) padded/truncated to LSTM_MAX_TIMESTEPS.
    """
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)  # (n_mfcc, T)
    mfcc = mfcc.T  # (T, n_mfcc)
    T = mfcc.shape[0]

    if T < LSTM_MAX_TIMESTEPS:
        pad_width = LSTM_MAX_TIMESTEPS - T
        pad = np.zeros((pad_width, N_MFCC), dtype=mfcc.dtype)
        mfcc_padded = np.vstack([mfcc, pad])
    else:
        mfcc_padded = mfcc[:LSTM_MAX_TIMESTEPS, :]

    return mfcc_padded


def build_feature_matrices(
    file_paths: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build feature matrices for:
    - Traditional ML (hand-crafted features): X_ml with shape (n_samples, n_features)
    - LSTM (MFCC sequences): X_lstm with shape (n_samples, LSTM_MAX_TIMESTEPS, N_MFCC)
    """
    ml_features: List[np.ndarray] = []
    lstm_features: List[np.ndarray] = []

    for path in file_paths:
        signal = load_audio_file(path)
        ml_feat = extract_handcrafted_features(signal)
        lstm_seq = extract_mfcc_sequence(signal)
        ml_features.append(ml_feat)
        lstm_features.append(lstm_seq)

    X_ml = np.stack(ml_features, axis=0)
    X_lstm = np.stack(lstm_features, axis=0)
    return X_ml, X_lstm

