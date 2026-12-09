# ============================================================
# Song Mood Classification Project
# common.py - shared paths, labels, text cleaning and helpers
#
# Every script (and the Streamlit app) imports from here so
# the mood labels, the cleaning function and the file paths
# are defined in ONE place.
# ============================================================

import re
import string
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# Paths  (scripts/ sits next to dataset/, models/, outputs/)
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODELS_DIR = PROJECT_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

for _folder in (DATASET_DIR, MODELS_DIR, OUTPUTS_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Mood labels - MUST match 04_generate_labels.py (8 moods)
# ------------------------------------------------------------

MOOD_ENCODING = {
    "Happy": 0,
    "Sad": 1,
    "Energetic": 2,
    "Relaxing": 3,
    "Romantic": 4,
    "Angry": 5,
    "Nostalgic": 6,
    "Hopeful": 7,
}

MOOD_NAMES = {value: key for key, value in MOOD_ENCODING.items()}
CLASS_LABELS = [MOOD_NAMES[i] for i in sorted(MOOD_NAMES)]
NUM_CLASSES = len(CLASS_LABELS)

# ------------------------------------------------------------
# Text cleaning - identical to 03_clean_dataset.py
# ------------------------------------------------------------

_stop_words = None
_lemmatizer = None


def _load_nltk_tools():
    global _stop_words, _lemmatizer
    if _stop_words is None:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        _stop_words = set(stopwords.words("english"))
        _lemmatizer = WordNetLemmatizer()


def clean_text(text):
    _load_nltk_tools()

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = [w for w in text.split() if w not in _stop_words]
    words = [_lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


# ------------------------------------------------------------
# Data / model loading helpers
# ------------------------------------------------------------

def load_tfidf_data():
    """Returns X_train, X_test (sparse) and y_train, y_test (Series)."""
    from scipy.sparse import load_npz

    X_train = load_npz(MODELS_DIR / "X_train_tfidf.npz")
    X_test = load_npz(MODELS_DIR / "X_test_tfidf.npz")
    y_train = pd.read_csv(MODELS_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(MODELS_DIR / "y_test.csv").iloc[:, 0]
    return X_train, X_test, y_train, y_test


def load_vectorizer():
    return joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")


def load_model(file_name):
    # XGBoost is stored in its own portable JSON format (pickles of
    # XGBoost models are fragile across machines and versions).
    if file_name.endswith(".json"):
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(str(MODELS_DIR / file_name))
        return model
    return joblib.load(MODELS_DIR / file_name)


def labels_for(model):
    """Readable class names in the same order as model.classes_."""
    return [MOOD_NAMES[int(c)] for c in model.classes_]


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def evaluate_predictions(y_true, y_pred):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score
    )
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (weighted)": precision_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "F1 (weighted)": f1_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "F1 (macro)": f1_score(
            y_true, y_pred, average="macro", zero_division=0),
    }


def multiclass_brier(y_true, probs, classes):
    y_true = np.asarray(y_true)
    onehot = (y_true[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def expected_calibration_error(y_true, probs, classes, n_bins=10):
    """Top-label ECE: gap between confidence and accuracy, per bin."""
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    confidence = probs.max(axis=1)
    predicted = classes[probs.argmax(axis=1)]
    correct = (predicted == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean()
                                       - confidence[in_bin].mean())
    return float(ece)


# ------------------------------------------------------------
# Uncertainty estimation
# ------------------------------------------------------------

# Tune these with 13_uncertainty.py (it prints accuracy by level).
CONFIDENCE_THRESHOLD = 0.50     # top probability below this -> uncertain
MARGIN_THRESHOLD = 0.15         # top1 - top2 below this -> uncertain
ENTROPY_THRESHOLD = 0.75        # normalised entropy above this -> uncertain


def entropy_normalised(probs):
    """Shannon entropy divided by log(K): 0 = certain, 1 = totally unsure."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    k = probs.shape[-1]
    return -np.sum(probs * np.log(probs), axis=-1) / np.log(k)


def prediction_margin(probs):
    probs = np.asarray(probs, dtype=float)
    ordered = np.sort(probs, axis=-1)
    return ordered[..., -1] - ordered[..., -2]


def uncertainty_level(confidence, margin, entropy):
    """Returns (level, [reasons]) for ONE prediction."""
    reasons = []
    if confidence < CONFIDENCE_THRESHOLD:
        reasons.append(f"low confidence ({confidence:.0%})")
    if margin < MARGIN_THRESHOLD:
        reasons.append(f"top two moods are close (gap {margin:.0%})")
    if entropy > ENTROPY_THRESHOLD:
        reasons.append(f"probability is spread across many moods "
                       f"(entropy {entropy:.2f})")

    if len(reasons) >= 2:
        return "High uncertainty", reasons
    if len(reasons) == 1:
        return "Moderate uncertainty", reasons
    return "Low uncertainty", reasons


def analyse_prediction(probs):
    """Full uncertainty summary for one probability vector."""
    probs = np.asarray(probs, dtype=float)
    confidence = float(probs.max())
    margin = float(prediction_margin(probs))
    entropy = float(entropy_normalised(probs))
    level, reasons = uncertainty_level(confidence, margin, entropy)
    return {
        "confidence": confidence,
        "margin": margin,
        "entropy": entropy,
        "level": level,
        "reasons": reasons,
    }


# ------------------------------------------------------------
# Temperature scaling (post-hoc calibration)
# ------------------------------------------------------------

class TemperatureScaledModel:
    """Wraps a fitted classifier with predict_proba and sharpens or
    softens its probabilities:  p_i  ~  p_i ** (1 / T).
    T < 1 -> sharper (fixes under-confidence), T > 1 -> softer."""

    def __init__(self, base_model, temperature=1.0):
        self.base_model = base_model
        self.temperature = float(temperature)
        self.classes_ = base_model.classes_

    def predict_proba(self, X):
        probs = np.clip(self.base_model.predict_proba(X), 1e-12, 1.0)
        scaled = probs ** (1.0 / self.temperature)
        return scaled / scaled.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fit_temperature(oof_probs, y_true, classes):
    """Find T that minimises log loss on out-of-fold probabilities."""
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import log_loss

    oof_probs = np.clip(oof_probs, 1e-12, 1.0)

    def loss(t):
        scaled = oof_probs ** (1.0 / t)
        scaled /= scaled.sum(axis=1, keepdims=True)
        return log_loss(y_true, scaled, labels=classes)

    return float(minimize_scalar(loss, bounds=(0.2, 3.0),
                                 method="bounded").x)
