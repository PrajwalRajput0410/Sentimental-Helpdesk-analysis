import os
from typing import Tuple

import joblib
import nltk
from nltk.corpus import movie_reviews
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import MODELS_DIR, RANDOM_STATE


def _ensure_nltk_corpora():
    try:
        movie_reviews.categories()
    except LookupError:
        nltk.download("movie_reviews")


def train_text_sentiment_model() -> Tuple[Pipeline, dict]:
    """
    Train a simple text sentiment model (positive/negative) using NLTK movie_reviews.
    """
    _ensure_nltk_corpora()

    docs = []
    labels = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            docs.append(movie_reviews.raw(fileid))
            labels.append(category)

    X_train, X_test, y_train, y_test = train_test_split(
        docs,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipeline, os.path.join(MODELS_DIR, "text_sentiment.pkl"))

    return pipeline, report


def load_text_sentiment_model() -> Pipeline:
    path = os.path.join(MODELS_DIR, "text_sentiment.pkl")
    if not os.path.exists(path):
        model, _ = train_text_sentiment_model()
        return model
    return joblib.load(path)


def predict_text_sentiment(text: str):
    model = load_text_sentiment_model()
    proba = model.predict_proba([text])[0]
    label = model.predict([text])[0]
    label_idx = list(model.classes_).index(label)
    confidence = float(proba[label_idx])
    return {"label": label, "confidence": confidence}

