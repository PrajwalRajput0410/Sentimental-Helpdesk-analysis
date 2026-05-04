## Speech Sentiment Analysis from Audio

This project is a complete, beginner-friendly **Speech Sentiment Analysis** pipeline in Python.  
It classifies human speech audio into **Positive**, **Negative**, or **Neutral** sentiment using:

- **Traditional ML** (Logistic Regression)
- **Deep Learning** (LSTM)
- **Audio features** from `librosa` (MFCC, Chroma, Spectral Contrast, Mel Spectrogram)
- Optional **Speech-to-Text + Text Sentiment** using `SpeechRecognition`, `NLTK`, and `scikit-learn`.

The project also includes:

- Evaluation metrics (accuracy, precision, recall, F1-score)
- Confusion matrix and training curves
- Simple **Streamlit UI** to upload/record audio and get predictions
- Model saving / loading for inference

---

### 1. Project Structure

```text
speech-sentiment/
├─ requirements.txt
├─ README.md
├─ data/
│  └─ raw_audio/              # Put downloaded dataset here (e.g., RAVDESS/TESS)
├─ models/
│  ├─ audio_logreg.pkl        # Trained traditional ML model (created after training)
│  ├─ audio_scaler.pkl        # Scaler for ML features
│  ├─ label_encoder.pkl       # Label encoder for sentiments
│  └─ audio_lstm.h5           # Trained LSTM model (created after training)
├─ src/
│  ├─ config.py
│  ├─ data_utils.py
│  ├─ features.py
│  ├─ models_audio.py
│  ├─ text_sentiment.py
│  ├─ train_models.py
│  └─ visualize.py
└─ app_streamlit.py           # Streamlit UI
```

---

### 2. Sample Dataset Links

You can use any open speech emotion dataset. Recommended options:

- **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song)  
  - Kaggle: `https://www.kaggle.com/datasets/ujjalchandraojha/ravdess-emotional-speech-audio`
- **TESS** (Toronto Emotional Speech Set)  
  - Kaggle: `https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess`

Download one of these datasets and place the WAV files under `data/raw_audio/` (you can keep the original folder structure).

---

### 3. Installation

#### 3.1. Create and activate virtual environment (recommended)

```bash
cd speech-sentiment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

#### 3.2. Install dependencies

```bash
pip install -r requirements.txt
```

On first run, NLTK corpora will be downloaded automatically when training text models.

---

### 4. Configuration

All main paths and simple hyperparameters live in `src/config.py`.

Key options you can edit:

- `DATA_DIR`: where your audio dataset lives (`data/raw_audio`)
- `SAMPLE_RATE`: target sampling rate for audio loading
- `LSTM_MAX_TIMESTEPS`: maximum number of MFCC time steps for padding/truncating
- `TEST_SIZE`: test split ratio

---

### 5. Running Training (Audio Sentiment)

From the project root:

```bash
python -m src.train_models --dataset_dir data/raw_audio
```

This script will:

- Walk through audio files in `dataset_dir`
- Map dataset emotions to **Positive/Negative/Neutral**
- Extract audio features:
  - MFCC (mean and std)
  - Chroma (mean and std)
  - Spectral Contrast (mean and std)
  - Mel Spectrogram (mean and std)
- Train:
  - **Logistic Regression** on hand-crafted features
  - **LSTM** on MFCC sequences
- Evaluate with:
  - Accuracy, precision, recall, F1-score
  - Confusion matrix (via seaborn)
  - Training vs validation accuracy plot
- Save:
  - `models/audio_logreg.pkl`
  - `models/audio_scaler.pkl`
  - `models/label_encoder.pkl`
  - `models/audio_lstm.h5`
  - Plots in `models/` (PNG files)

---

### 6. Streamlit User Interface

After training models, run:

```bash
streamlit run app_streamlit.py
```

The UI allows you to:

- Upload a WAV file
- (Optional) Record audio via microphone if supported by your browser / OS
- Predict **audio sentiment** (Positive / Negative / Neutral)
- See **confidence scores** (model probabilities)
- (Optional) Convert speech to text and run **text sentiment analysis**

---

### 7. Text Sentiment (Optional)

The project includes a simple **text sentiment** module using `NLTK` and `scikit-learn`.

`src/text_sentiment.py`:

- Downloads NLTK corpora (e.g., `movie_reviews`) on first use
- Builds a `TfidfVectorizer + LogisticRegression` pipeline
- Trains a binary/ternary text sentiment classifier (Positive / Negative, and optionally Neutral if data available)
- Exposes helper functions to:
  - Train and persist the text model
  - Load the text model
  - Predict sentiment for raw text

The Streamlit app can:

- Use `SpeechRecognition` to transcribe audio to text
- Run the text through the text sentiment model
- Display text sentiment alongside audio sentiment

---

### 8. Running in Jupyter Notebook or Google Colab

You can either:

- Use the included Python modules directly in a notebook, or
- Copy the core training and evaluation cells into a Colab notebook.

#### 8.1. Local Jupyter Notebook

1. Install Jupyter:

   ```bash
   pip install jupyter
   ```

2. Start notebook:

   ```bash
   jupyter notebook
   ```

3. In a new notebook, you can do:

   ```python
   from src.config import DATA_DIR
   from src.data_utils import load_audio_dataset
   from src.features import build_feature_matrices
   from src.models_audio import train_logreg_model, train_lstm_model
   from src.visualize import plot_confusion_matrix, plot_training_history, plot_feature_distributions
   ```

4. Follow the step-by-step comments in `src/train_models.py` to reproduce the pipeline as notebook cells.

#### 8.2. Google Colab

1. Upload the project folder (or a ZIP of it) to Colab, or clone from your own Git repo.
2. In a Colab cell:

   ```python
   !pip install -r requirements.txt
   ```

3. Mount/Upload your audio dataset to `/content/data/raw_audio`.
4. Run:

   ```python
   !python -m src.train_models --dataset_dir data/raw_audio
   ```

   Or import modules and call functions directly as in the local Jupyter example.

---

### 9. CLI Usage (Without UI)

You can also run inference directly from the terminal using small snippets like:

```bash
python -c "from src.models_audio import predict_audio_file; print(predict_audio_file('path/to/audio.wav'))"
```

Or by writing a separate `cli_infer.py` that uses `src.features.extract_handcrafted_features` and the saved models.

---

### 10. Notes and Tips

- **File formats**: prefer mono `.wav` files with consistent sampling rate (e.g., 16 kHz).
- **Dataset balance**: try to balance Positive/Negative/Neutral counts for better performance.
- **GPU**: training the LSTM is faster on a GPU, but small datasets will also work on CPU.
- **Extensibility**: you can:
  - Add more emotions or sentiments
  - Swap LSTM with 1D CNN or more complex architectures
  - Integrate better text sentiment datasets (e.g., `IMDB`, `SST-2`).

This project is intended as a **teaching and experimentation** scaffold. Feel free to modify, extend, and adapt it for your own research or applications.

