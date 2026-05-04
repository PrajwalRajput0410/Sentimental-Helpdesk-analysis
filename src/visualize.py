from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import LabelEncoder


def plot_confusion_matrix(cm: np.ndarray, classes, title: str, save_path: str = None):
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()


def plot_training_history(
    history: Dict, title: str = "LSTM Training", save_path: str = None
):
    plt.figure(figsize=(6, 4))
    plt.plot(history["accuracy"], label="train_accuracy")
    plt.plot(history["val_accuracy"], label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()


def plot_feature_distributions(
    X: np.ndarray, y_encoded: np.ndarray, label_encoder: LabelEncoder, save_path: str
):
    """
    Plot simple feature distributions (first two features) for illustration.
    """
    import pandas as pd

    df = pd.DataFrame(X[:, :4], columns=["f1", "f2", "f3", "f4"])
    df["label"] = label_encoder.inverse_transform(y_encoded)

    plt.figure(figsize=(6, 4))
    sns.kdeplot(
        data=df,
        x="f1",
        hue="label",
        common_norm=False,
        fill=True,
        alpha=0.4,
    )
    plt.title("Feature f1 distribution by sentiment")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

