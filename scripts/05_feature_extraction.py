# ============================================================
# Song Mood Classification Project
# STEP 5 - TF-IDF Feature Extraction  (8 moods)
# ============================================================

import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DATASET_DIR, MODELS_DIR, CLASS_LABELS, MOOD_NAMES

print("=" * 60)
print("LOADING TRAIN / TEST DATA")
print("=" * 60)

train_df = pd.read_csv(DATASET_DIR / "train.csv")
test_df = pd.read_csv(DATASET_DIR / "test.csv")

# Safety: remove rows whose cleaned lyric is empty / missing
train_df = train_df.dropna(subset=["Clean_Lyric"])
test_df = test_df.dropna(subset=["Clean_Lyric"])

print("Train:", train_df.shape, " Test:", test_df.shape)

# Make sure the labels really are the 8-mood encoding
found = sorted(train_df["Mood_Encoded"].unique())
print("Mood ids found in training data:", found)
if found != sorted(MOOD_NAMES):
    raise ValueError(
        f"Expected mood ids {sorted(MOOD_NAMES)} but found {found}. "
        "Re-run 04_generate_labels.py first."
    )

X_train, y_train = train_df["Clean_Lyric"], train_df["Mood_Encoded"]
X_test, y_test = test_df["Clean_Lyric"], test_df["Mood_Encoded"]

print("\nTraining class distribution:")
print(train_df["Mood_Encoded"].map(MOOD_NAMES).value_counts())

print("\n" + "=" * 60)
print("FITTING TF-IDF (training data only)")
print("=" * 60)

# Settings chosen by cross-validation in 05b_tune_models.py
vectorizer = TfidfVectorizer(max_features=8000, min_df=2, max_df=0.95,
                             sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape :", X_test_tfidf.shape)
print("Vocabulary size      :", len(vectorizer.vocabulary_))

joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
save_npz(MODELS_DIR / "X_train_tfidf.npz", X_train_tfidf)
save_npz(MODELS_DIR / "X_test_tfidf.npz", X_test_tfidf)
y_train.to_csv(MODELS_DIR / "y_train.csv", index=False)
y_test.to_csv(MODELS_DIR / "y_test.csv", index=False)

print("\nSaved vectorizer, matrices and labels to:", MODELS_DIR)
print("STEP 5 COMPLETED SUCCESSFULLY")
