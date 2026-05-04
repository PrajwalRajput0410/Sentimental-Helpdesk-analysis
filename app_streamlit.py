import os
import tempfile
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import speech_recognition as sr
import streamlit as st

from src.config import SAMPLE_RATE
from src.data_utils import load_audio_file
from src.features import extract_handcrafted_features, extract_mfcc_sequence
from src.models_audio import load_audio_models
from src.text_sentiment import predict_text_sentiment


st.set_page_config(
    page_title="Speech Sentiment Analysis System",
    page_icon="🎙️",
    layout="wide",
)


def _init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"


_init_session_state()


@st.cache_resource
def _load_models():
    return load_audio_models()


def _predict_from_signal(signal: np.ndarray) -> Dict:
    logreg_model, scaler, label_encoder, lstm_model = _load_models()

    ml_feat = extract_handcrafted_features(signal, sr=SAMPLE_RATE)
    lstm_seq = extract_mfcc_sequence(signal, sr=SAMPLE_RATE)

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
        "labels": label_encoder.classes_.tolist(),
        "audio_logreg": {
            "label": label_ml,
            "confidence": conf_ml,
            "probs": probs_ml.tolist(),
        },
        "audio_lstm": {
            "label": label_lstm,
            "confidence": conf_lstm,
            "probs": probs_lstm.tolist(),
        },
    }


def _sentiment_color(label: str) -> str:
    label_lower = label.lower()
    if "pos" in label_lower:
        return "#22c55e"  # green
    if "neg" in label_lower:
        return "#ef4444"  # red
    return "#eab308"  # yellow / neutral


def _sentiment_badge(label: str) -> str:
    color = _sentiment_color(label)
    text = "black"
    return (
        f"<span style='background-color:{color}; color:{text}; "
        f"padding:4px 12px; border-radius:999px; font-weight:600;'>"
        f"{label}</span>"
    )


def _render_waveform(signal: np.ndarray, sample_rate: int, accent_color: str = "#2563eb") -> None:
    duration = len(signal) / sample_rate
    times = np.linspace(0, duration, num=len(signal))

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(times, signal, color=accent_color, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Audio Waveform")
    ax.grid(alpha=0.2)
    st.pyplot(fig, clear_figure=True)


def _transcribe_audio_file(path: str) -> Optional[str]:
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(path) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Speech recognition failed: {exc}")
        return None


def _update_history(
    source: str,
    audio_label: Optional[str],
    audio_conf: Optional[float],
    text_label: Optional[str],
    text_conf: Optional[float],
) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state["history"].append(
        {
            "timestamp": ts,
            "source": source,
            "audio_sentiment": audio_label,
            "audio_confidence": audio_conf,
            "text_sentiment": text_label,
            "text_confidence": text_conf,
        }
    )


def _render_home_page() -> None:
    st.markdown("## 🎙️ Speech Sentiment Analysis System")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
Welcome to the **Speech Sentiment Analysis System**.  

This web application lets you:

- 🔊 **Upload speech audio** and automatically convert it to text  
- 🧠 **Analyze sentiment** as Positive, Negative, or Neutral  
- 📊 **Visualize predictions** with interactive charts and dashboards  
- 🧾 **Explore summary statistics** for your analyses  
            """
        )
    with col2:
        st.markdown(
            """
### ✨ Features
- Real-time audio sentiment prediction  
- Speech-to-text transcription  
- Interactive dashboard & charts  
- Clean, responsive UI built with Streamlit  
            """
        )

    st.markdown("---")
    st.markdown("### 🚀 Get Started")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Upload & Analysis 📂"):
            st.session_state["current_page"] = "Upload & Analysis"
    with col_b:
        if st.button("Dashboard 📊"):
            st.session_state["current_page"] = "Dashboard"
    with col_c:
        if st.button("About ℹ️"):
            st.session_state["current_page"] = "About"


def _render_upload_analysis_page() -> None:
    st.markdown("## 📂 Upload & Analysis")
    st.markdown(
        "Upload a `.wav` or `.mp3` file, convert speech to text, and analyze the sentiment."
    )

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload an audio file",
            type=["wav", "mp3"],
            help="Supported formats: WAV, MP3",
        )

    with col_info:
        st.markdown(
            """
**Tips**  
- Use clear speech for better transcription  
- Short clips (5–30 seconds) work best  
- Ensure your internet is available for Google Speech API  
            """
        )

    if not uploaded_file:
        return

    st.audio(uploaded_file, format="audio/wav")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    audio_sentiment_label: Optional[str] = None
    audio_sentiment_conf: Optional[float] = None
    text_label: Optional[str] = None
    text_conf: Optional[float] = None

    try:
        with st.spinner("Analyzing audio sentiment..."):
            signal = load_audio_file(temp_path, sample_rate=SAMPLE_RATE)
            _render_waveform(signal, SAMPLE_RATE)
            audio_preds = _predict_from_signal(signal)

        st.markdown("### 🎧 Audio Sentiment")
        col_ml, col_dl = st.columns(2)

        with col_ml:
            st.markdown("**Logistic Regression (Audio)**")
            label_ml = audio_preds["audio_logreg"]["label"]
            conf_ml = audio_preds["audio_logreg"]["confidence"]
            audio_sentiment_label = label_ml
            audio_sentiment_conf = conf_ml
            st.markdown(_sentiment_badge(label_ml), unsafe_allow_html=True)
            st.caption(f"Confidence: `{conf_ml:.2f}`")
            st.progress(int(conf_ml * 100))

        with col_dl:
            st.markdown("**LSTM (Audio)**")
            label_lstm = audio_preds["audio_lstm"]["label"]
            conf_lstm = audio_preds["audio_lstm"]["confidence"]
            st.markdown(_sentiment_badge(label_lstm), unsafe_allow_html=True)
            st.caption(f"Confidence: `{conf_lstm:.2f}`")
            st.progress(int(conf_lstm * 100))

        # Probability chart for audio models
        labels = audio_preds["labels"]
        df_probs = pd.DataFrame(
            {
                "Sentiment": labels,
                "Audio (Logistic Regression)": audio_preds["audio_logreg"]["probs"],
                "Audio (LSTM)": audio_preds["audio_lstm"]["probs"],
            }
        ).set_index("Sentiment")

        st.markdown("#### 📈 Audio Model Confidence Distribution")
        st.bar_chart(df_probs)

        st.markdown("---")
        st.markdown("### 📝 Speech-to-Text & Text Sentiment")

        if st.button("Convert Speech to Text & Analyze Sentiment 🧠"):
            with st.spinner("Transcribing and analyzing text sentiment..."):
                text = _transcribe_audio_file(temp_path)
                if text:
                    st.markdown("**Transcribed Text**")
                    st.info(text)

                    text_pred = predict_text_sentiment(text)
                    text_label = text_pred["label"]
                    text_conf = float(text_pred["confidence"])

                    st.markdown("**Text Sentiment**")
                    st.markdown(
                        f"{_sentiment_badge(text_label)} (confidence `{text_conf:.2f}`)",
                        unsafe_allow_html=True,
                    )
                    st.progress(int(text_conf * 100))

        _update_history(
            source="Upload",
            audio_label=audio_sentiment_label,
            audio_conf=audio_sentiment_conf,
            text_label=text_label,
            text_conf=text_conf,
        )
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def _render_dashboard_page() -> None:
    st.markdown("## 📊 Dashboard")
    st.markdown(
        "Overview of sentiment predictions across your current session. "
        "Run some analyses on the Upload & Analysis page to populate this dashboard."
    )

    history: List[Dict] = st.session_state["history"]
    if not history:
        st.info("No data available yet. Run at least one analysis to see the dashboard.")
        return

    df = pd.DataFrame(history)

    col_metrics = st.columns(3)
    with col_metrics[0]:
        st.metric("Total Analyses", len(df))
    with col_metrics[1]:
        pos_count = (df["audio_sentiment"] == "Positive").sum()
        st.metric("Positive (audio)", int(pos_count))
    with col_metrics[2]:
        neg_count = (df["audio_sentiment"] == "Negative").sum()
        st.metric("Negative (audio)", int(neg_count))

    st.markdown("---")

    st.markdown("### 📈 Recent Analyses")
    st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)


def _render_about_page() -> None:
    st.markdown("## ℹ️ About This Project")

    st.markdown(
        """
The **Speech Sentiment Analysis System** combines audio processing, deep learning,
and natural language processing to understand how people *feel* when they speak.

### 🧱 Technology Stack
- **Python** for the core implementation  
- **Streamlit** for the interactive web UI  
- **librosa** and audio utilities for feature extraction  
- **Scikit-learn** for traditional ML models  
- **TensorFlow / Keras** for LSTM-based deep learning models  
- **SpeechRecognition** (Google Web Speech API) for speech-to-text  
- **Matplotlib / Pandas** for charts and data handling  
        """
    )

    st.markdown("### 👨‍💻 Developer")
    st.markdown(
        """
- Name: *Your Name Here*  
- Role: Machine Learning / Data Science Enthusiast  
- Interests: Audio processing, NLP, deep learning, interactive ML apps  
        """
    )


def _render_contact_page() -> None:
    st.markdown("## ✉️ Contact")
    st.markdown(
        "Have feedback, questions, or ideas? Fill out this simple form. "
        "This is a demo-only form (no backend)."
    )

    with st.form("contact_form"):
        name = st.text_input("Name")
        email = st.text_input("Email")
        message = st.text_area("Message", height=150)

        submitted = st.form_submit_button("Send Message 🚀")

    if submitted:
        if not name or not email or not message:
            st.warning("Please fill in all fields before submitting.")
        else:
            st.success(
                "Thank you for reaching out! This is a demo form, "
                "so your message was not actually sent."
            )


def _render_sidebar() -> str:
    pages = ["Home", "Upload & Analysis", "Dashboard", "About", "Contact"]
    icons = {
        "Home": "🏠",
        "Upload & Analysis": "📂",
        "Dashboard": "📊",
        "About": "ℹ️",
        "Contact": "✉️",
    }

    with st.sidebar:
        st.markdown(
            """
            <style>
            /* App background and layout */
            [data-testid="stAppViewContainer"] {
                background: radial-gradient(circle at top, #1f2937 0, #020617 55%, #000000 100%);
            }
            .main .block-container {
                padding-top: 2.5rem;
                padding-bottom: 2.5rem;
                padding-left: 3rem;
                padding-right: 3rem;
                max-width: 1200px;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #020617 0%, #0f172a 40%, #020617 100%);
                color: #e5e7eb;
            }
            .sidebar-title {
                font-weight: 700;
                font-size: 1.2rem;
                padding-bottom: 0.5rem;
            }
            .sidebar-subtitle {
                font-size: 0.8rem;
                opacity: 0.8;
                margin-bottom: 1rem;
            }

            /* Global typography */
            h1, h2, h3 {
                letter-spacing: 0.02em;
            }

            /* Primary buttons */
            .stButton > button {
                border-radius: 999px !important;
                border: 1px solid rgba(148,163,184,0.6);
                background: linear-gradient(120deg, #38bdf8, #6366f1);
                color: #0b1120;
                font-weight: 600;
                box-shadow: 0 6px 18px rgba(59,130,246,0.25);
                transition: all 0.15s ease-out;
            }
            .stButton > button:hover {
                transform: translateY(-1px) scale(1.01);
                box-shadow: 0 10px 26px rgba(59,130,246,0.35);
                border-color: rgba(129,140,248,0.95);
            }

            /* Inputs */
            .stTextInput > div > div > input,
            .stTextArea textarea {
                background-color: rgba(15,23,42,0.85);
                border-radius: 0.75rem;
                border: 1px solid rgba(51,65,85,0.9);
                color: #e5e7eb;
            }
            .stTextInput > div > div > input:focus,
            .stTextArea textarea:focus {
                border-color: #22c55e;
                box-shadow: 0 0 0 1px rgba(34,197,94,0.7);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="sidebar-title">🎙️ Speech Sentiment</div>'
            '<div class="sidebar-subtitle">Analyze emotions in speech</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Navigation")

        current = st.session_state["current_page"]
        chosen = current

        for p in pages:
            btn_label = f"{icons.get(p, '')}  {p}"
            if st.button(btn_label, key=f"nav_{p}", use_container_width=True):
                chosen = p

        st.markdown("---")
        st.markdown(
            """
**Speech Sentiment Analysis System**  
Built with ❤️ using Streamlit.
            """
        )

    st.session_state["current_page"] = chosen
    return chosen


def main() -> None:
    page = _render_sidebar()

    if page == "Home":
        _render_home_page()
    elif page == "Upload & Analysis":
        _render_upload_analysis_page()
    elif page == "Dashboard":
        _render_dashboard_page()
    elif page == "About":
        _render_about_page()
    elif page == "Contact":
        _render_contact_page()

    st.markdown(
        "---\n"
        "Models must be trained first using "
        "`python -m src.train_models --dataset_dir data/raw_audio` before running this app."
    )


if __name__ == "__main__":
    main()

