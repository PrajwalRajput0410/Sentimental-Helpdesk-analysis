import os
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking

from .config import (
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    BATCH_SIZE,
    EPOCHS,
)
from .features import extract_handcrafted_features, extract_mfcc_sequence
from .data_utils import load_audio_file


def train_logreg_model(
    X: np.ndarray, y: np.ndarray
) -> Tuple[LogisticRegression, StandardScaler, LabelEncoder, Dict]:
    """Train a Logistic Regression classifier on hand-crafted audio features."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    # Keep initialization compatible across scikit-learn versions/forks.
    # For multi-class, 'lbfgs' supports multinomial when available; otherwise it falls back safely.
    clf = LogisticRegression(
        max_iter=300,
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=label_encoder.classes_, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred,
        "label_encoder": label_encoder,
    }
    return clf, scaler, label_encoder, metrics


def build_lstm_model(input_shape: Tuple[int, int], num_classes: int) -> Sequential:
    """Build a simple LSTM-based classifier for MFCC sequences."""
    model = Sequential(
        [
            Masking(mask_value=0.0, input_shape=input_shape),
            LSTM(64, return_sequences=False),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def train_lstm_model(
    X: np.ndarray, y: np.ndarray
) -> Tuple[Sequential, LabelEncoder, Dict]:
    """Train an LSTM model on MFCC sequences."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    num_classes = len(label_encoder.classes_)
    input_shape = X_train.shape[1:]  # (timesteps, features)
    model = build_lstm_model(input_shape, num_classes)

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=label_encoder.classes_, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred,
        "history": history.history,
        "label_encoder": label_encoder,
    }
    return model, label_encoder, metrics


def save_audio_models(
    logreg_model: LogisticRegression,
    scaler: StandardScaler,
    label_encoder: LabelEncoder,
    lstm_model,
) -> None:
    """Persist trained models and preprocessing objects."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(logreg_model, os.path.join(MODELS_DIR, "audio_logreg.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "audio_scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    lstm_model.save(os.path.join(MODELS_DIR, "audio_lstm.h5"))


def load_audio_models():
    """Load trained audio sentiment models and preprocessing objects."""
    logreg_model = joblib.load(os.path.join(MODELS_DIR, "audio_logreg.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "audio_scaler.pkl"))
    label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    from tensorflow.keras.models import load_model

    lstm_model = load_model(os.path.join(MODELS_DIR, "audio_lstm.h5"))
    return logreg_model, scaler, label_encoder, lstm_model


def predict_audio_file(path: str):
    """
    Convenience helper to predict sentiment for a single audio file using both models.
    Returns a dict of:
    - 'logreg': (label, confidence)
    - 'lstm': (label, confidence)
    """
    logreg_model, scaler, label_encoder, lstm_model = load_audio_models()

    signal = load_audio_file(path)
    ml_feat = extract_handcrafted_features(signal)
    lstm_seq = extract_mfcc_sequence(signal)

    X_ml = scaler.transform(ml_feat.reshape(1, -1))
    probs_ml = logreg_model.predict_proba(X_ml)[0]
    idx_ml = int(np.argmax(probs_ml))
    label_ml = label_encoder.inverse_transform([idx_ml])[0]
    conf_ml = float(probs_ml[idx_ml])

    X_lstm = np.expand_dims(lstm_seq, axis=0)
    probs_lstm = lstm_model.predict(X_lstm)[0]
    idx_lstm = int(np.argmax(probs_lstm))
    label_lstm = label_encoder.inverse_transform([idx_lstm])[0]
    conf_lstm = float(probs_lstm[idx_lstm])

    return {
        "logreg": {"label": label_ml, "confidence": conf_ml},
        "lstm": {"label": label_lstm, "confidence": conf_lstm},
    }

