import os
from typing import List, Tuple

import librosa
import numpy as np

from .config import SAMPLE_RATE


SENTIMENT_MAPPING = {
    # Common emotion names mapped to coarse sentiment
    "angry": "negative",
    "anger": "negative",
    "sad": "negative",
    "sadness": "negative",
    "fear": "negative",
    "fearful": "negative",
    "disgust": "negative",
    "disgusted": "negative",
    "neutral": "neutral",
    "calm": "neutral",
    "boredom": "neutral",
    "happy": "positive",
    "happiness": "positive",
    "excited": "positive",
    "surprise": "positive",
    "surprised": "positive",
    "pleasure": "positive",
}


def _infer_emotion_from_filename(filename: str) -> str:
    """
    Try to infer a fine-grained emotion label from common dataset filename patterns.

    Supports:
    - RAVDESS codes (e.g., '03' = happy, '04' = sad, etc.)
    - Plain-text emotion tokens in the filename (e.g., 'angry', 'happy', 'neutral')
    """
    name = os.path.basename(filename).lower()

    # RAVDESS pattern: 02-01-06-01-02-01-12.wav
    parts = name.split("-")
    if len(parts) >= 3 and parts[1].isdigit() and len(parts[1]) == 2:
        emotion_code = parts[2]
        ravdess_map = {
            "01": "neutral",
            "02": "calm",
            "03": "happy",
            "04": "sad",
            "05": "angry",
            "06": "fearful",
            "07": "disgust",
            "08": "surprised",
        }
        if emotion_code in ravdess_map:
            return ravdess_map[emotion_code]

    # Fallback: look for emotion substrings
    for emo in SENTIMENT_MAPPING.keys():
        if emo in name:
            return emo

    return "neutral"


def emotion_to_sentiment(emotion: str) -> str:
    """Map a fine-grained emotion to coarse sentiment label."""
    emotion = emotion.lower()
    return SENTIMENT_MAPPING.get(emotion, "neutral")


def load_audio_file(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load and normalize an audio file to mono with a fixed sample rate."""
    signal, sr = librosa.load(path, sr=sample_rate, mono=True)
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    return signal


def load_audio_dataset(
    base_dir: str,
    extensions: Tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3"),
) -> Tuple[List[str], List[str]]:
    """
    Walk through base_dir, collect audio file paths and inferred sentiment labels.

    Returns
    -------
    file_paths : list of str
        Paths to audio files.
    sentiments : list of str
        Corresponding sentiment labels ('positive', 'negative', 'neutral').
    """
    file_paths: List[str] = []
    sentiments: List[str] = []

    for root, _, files in os.walk(base_dir):
        for f in files:
            if not f.lower().endswith(extensions):
                continue
            full_path = os.path.join(root, f)
            emotion = _infer_emotion_from_filename(f)
            sentiment = emotion_to_sentiment(emotion)
            file_paths.append(full_path)
            sentiments.append(sentiment)

    return file_paths, sentiments

