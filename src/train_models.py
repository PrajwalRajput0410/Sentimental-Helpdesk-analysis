import argparse
import os
from pprint import pprint

import numpy as np

from .config import DATA_DIR, MODELS_DIR
from .data_utils import load_audio_dataset
from .features import build_feature_matrices
from .models_audio import (
    save_audio_models,
    train_logreg_model,
    train_lstm_model,
)
from .visualize import (
    plot_confusion_matrix,
    plot_training_history,
    plot_feature_distributions,
)


def main(dataset_dir: str):
    print("Loading dataset from:", dataset_dir)
    file_paths, sentiments = load_audio_dataset(dataset_dir)

    if not file_paths:
        raise RuntimeError(
            f"No audio files found in '{dataset_dir}'. "
            f"Please download a dataset such as RAVDESS or TESS and place WAV files there."
        )

    print(f"Found {len(file_paths)} audio files.")
    print("Extracting features (this may take a while)...")

    X_ml, X_lstm = build_feature_matrices(file_paths)
    y = np.array(sentiments)

    print("Training Logistic Regression model...")
    logreg_model, scaler, label_encoder_ml, metrics_ml = train_logreg_model(X_ml, y)
    print("Logistic Regression accuracy:", metrics_ml["accuracy"])

    print("Training LSTM model...")
    lstm_model, label_encoder_lstm, metrics_lstm = train_lstm_model(X_lstm, y)
    print("LSTM accuracy:", metrics_lstm["accuracy"])

    # Sanity check: label encoders should have same classes and order
    assert list(label_encoder_ml.classes_) == list(
        label_encoder_lstm.classes_
    ), "Label encoders for ML and LSTM have different classes."

    print("Saving models...")
    save_audio_models(logreg_model, scaler, label_encoder_ml, lstm_model)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Visualizations for ML model
    cm_ml = metrics_ml["confusion_matrix"]
    classes = label_encoder_ml.classes_
    plot_confusion_matrix(
        cm_ml,
        classes=classes,
        title="Logistic Regression Confusion Matrix",
        save_path=os.path.join(MODELS_DIR, "cm_logreg.png"),
    )

    # Feature distribution
    plot_feature_distributions(
        scaler.transform(X_ml),
        label_encoder_ml.transform(y),
        label_encoder_ml,
        save_path=os.path.join(MODELS_DIR, "feature_distribution.png"),
    )

    # Visualizations for LSTM
    cm_lstm = metrics_lstm["confusion_matrix"]
    plot_confusion_matrix(
        cm_lstm,
        classes=classes,
        title="LSTM Confusion Matrix",
        save_path=os.path.join(MODELS_DIR, "cm_lstm.png"),
    )
    plot_training_history(
        metrics_lstm["history"],
        title="LSTM Training vs Validation Accuracy",
        save_path=os.path.join(MODELS_DIR, "lstm_training_history.png"),
    )

    print("\n=== Logistic Regression classification report ===")
    pprint(metrics_ml["classification_report"])
    print("\n=== LSTM classification report ===")
    pprint(metrics_lstm["classification_report"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train audio sentiment models (Logistic Regression + LSTM)."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=DATA_DIR,
        help=f"Directory containing audio files (default: {DATA_DIR})",
    )
    args = parser.parse_args()
    main(args.dataset_dir)

