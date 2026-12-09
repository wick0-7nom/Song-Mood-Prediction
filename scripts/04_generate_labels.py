# ============================================================
# Song Mood Classification Project
# STEP 4 - Eight-mood labeling (weighted lexicon scoring)
#
# Moods: Happy, Sad, Energetic, Relaxing,
#        Romantic, Angry, Nostalgic, Hopeful
#
# Method
#   1. Score every song against mood_lexicon.py using the RAW
#      lyric (stop-words kept, so phrases like "so happy" match).
#   2. Pick the highest-scoring mood if the evidence is strong
#      enough and clearly ahead of the runner-up.
#   3. Songs without clear evidence are "Unclassified" and are
#      NOT used for training (no random guessing).
#   4. Stratified 80/20 train/test split on Clean_Lyric.
#
# IMPORTANT: these are weak (rule-based) labels, not human
# annotations. See README "Limitations".
# ============================================================

import re
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from common import DATASET_DIR, OUTPUTS_DIR, MOOD_ENCODING, MOOD_NAMES
from mood_lexicon import MOOD_LEXICON

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

PHRASE_POINTS = 4
STRONG_POINTS = 3
MEDIUM_POINTS = 2
WEAK_POINTS = 1

MAX_MATCHES_PER_TERM = 2     # repeats of one term are capped
MINIMUM_RAW_SCORE = 4        # absolute evidence needed (points)
MINIMUM_Z_SCORE = 0.7        # must be clearly above the mood's average
MINIMUM_Z_GAP = 0.3          # lead (in z units) over the 2nd mood

INPUT_FILE = DATASET_DIR / "songs_cleaned.csv"
LABELED_FILE = DATASET_DIR / "songs_labeled.csv"
TRAIN_FILE = DATASET_DIR / "train.csv"
TEST_FILE = DATASET_DIR / "test.csv"
REVIEW_FILE = OUTPUTS_DIR / "mood_label_review.csv"

# ------------------------------------------------------------
# Load
# ------------------------------------------------------------

print("=" * 60)
print("LOADING CLEANED DATASET")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)
for column in ("Clean_Lyric", "Lyric_Raw"):
    if column not in df.columns:
        raise ValueError(f"{column} missing - re-run 03_clean_dataset.py")
df["Clean_Lyric"] = df["Clean_Lyric"].fillna("").astype(str)
df["Lyric_Raw"] = df["Lyric_Raw"].fillna("").astype(str)
print("Songs:", len(df))

# ------------------------------------------------------------
# Matching helpers
# ------------------------------------------------------------

def normalise(text):
    text = str(text).lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z']+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_forms(token):
    """A token plus its likely base forms (cries->cry, loving->love)."""
    forms = {token}
    if token.endswith("ies") and len(token) > 4:
        forms.add(token[:-3] + "y")
    if token.endswith("es") and len(token) > 3:
        forms.add(token[:-2])
    if token.endswith("s") and len(token) > 3:
        forms.add(token[:-1])
    if token.endswith("ing") and len(token) > 5:
        forms.add(token[:-3])
        forms.add(token[:-3] + "e")
        if len(token) > 6 and token[-4] == token[-5]:
            forms.add(token[:-4])                     # running -> run
    if token.endswith("ed") and len(token) > 4:
        forms.add(token[:-2])
        forms.add(token[:-1])
    return forms


def phrase_pattern(phrase):
    return re.compile(r"(?<![a-z'])" + re.escape(phrase) + r"(?![a-z'])")


COMPILED = {}
for mood, rules in MOOD_LEXICON.items():
    COMPILED[mood] = {
        "phrases": [phrase_pattern(p) for p in rules["phrases"]],
        "strong": set(rules["strong"]),
        "medium": set(rules["medium"]),
        "weak": set(rules["weak"]),
    }


def score_song(raw_lyric):
    text = normalise(raw_lyric)
    counts = Counter()
    for token in text.split():
        for form in word_forms(token):
            counts[form] += 1

    scores = {}
    for mood, rules in COMPILED.items():
        total = 0
        for pattern in rules["phrases"]:
            total += PHRASE_POINTS * min(
                len(pattern.findall(text)), MAX_MATCHES_PER_TERM)
        for words, points in ((rules["strong"], STRONG_POINTS),
                              (rules["medium"], MEDIUM_POINTS),
                              (rules["weak"], WEAK_POINTS)):
            for word in words:
                total += points * min(counts.get(word, 0),
                                      MAX_MATCHES_PER_TERM)
        scores[mood] = total

    return scores


# ------------------------------------------------------------
# Label
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATING MOOD LABELS")
print("=" * 60)

raw_scores = pd.DataFrame(df["Lyric_Raw"].apply(score_song).tolist(),
                          index=df.index)[list(MOOD_ENCODING)]

# Pass 2 - standardise each mood's score across the corpus.
# Pop lyrics mention "love" far more than "rage", so raw points would
# label almost everything Romantic. A z-score asks instead:
# "for which mood is this song unusually strong?"
z_scores = (raw_scores - raw_scores.mean()) / raw_scores.std()

moods = list(MOOD_ENCODING)
raw_values = raw_scores.values
z_values = z_scores.values
order = (-z_values).argsort(axis=1)
rows = range(len(df))
best_idx, second_idx = order[:, 0], order[:, 1]
best_z = z_values[rows, best_idx]
second_z = z_values[rows, second_idx]
best_raw = raw_values[rows, best_idx]

confident = ((best_z >= MINIMUM_Z_SCORE)
             & (best_z - second_z >= MINIMUM_Z_GAP)
             & (best_raw >= MINIMUM_RAW_SCORE))

df["Mood"] = [moods[i] if ok else "Unclassified"
              for i, ok in zip(best_idx, confident)]
df["Top_Mood"] = [moods[i] for i in best_idx]
df["Top_Score"] = best_raw
df["Second_Mood"] = [moods[i] for i in second_idx]
df["Second_Score"] = raw_values[rows, second_idx]
df["Mood_Score_Gap"] = (best_z - second_z).round(3)
for mood in moods:
    df[f"Score_{mood}"] = raw_scores[mood]
df["Mood_Encoded"] = df["Mood"].map(MOOD_ENCODING)

print(df["Mood"].value_counts())
print("\nPercentages:")
print((df["Mood"].value_counts(normalize=True) * 100).round(2))

model_df = df[df["Mood"] != "Unclassified"].copy()
print("\nClassified songs  :", len(model_df))
print("Unclassified songs:", (df["Mood"] == "Unclassified").sum())

class_counts = model_df["Mood"].value_counts()
missing = [m for m in MOOD_ENCODING if m not in class_counts.index]
if missing or class_counts.min() < 10:
    raise ValueError(f"Too few songs for: {missing or class_counts.idxmin()}")

# ------------------------------------------------------------
# Review file (for manual checking of labels)
# ------------------------------------------------------------

review_cols = [c for c in ["Artist", "Title", "Mood", "Top_Mood", "Top_Score",
                           "Second_Mood", "Second_Score", "Mood_Score_Gap"]
               if c in df.columns]
review_cols += [f"Score_{m}" for m in MOOD_ENCODING]
df[review_cols].to_csv(REVIEW_FILE, index=False)

# ------------------------------------------------------------
# Split
# ------------------------------------------------------------

X = model_df["Clean_Lyric"]
y = model_df["Mood_Encoded"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

def make_split(X_part, y_part):
    out = pd.DataFrame({"Clean_Lyric": X_part, "Mood_Encoded": y_part})
    out["Mood"] = out["Mood_Encoded"].map(MOOD_NAMES)
    return out

train_df, test_df = make_split(X_train, y_train), make_split(X_test, y_test)

df.to_csv(LABELED_FILE, index=False)
train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

print("\nTrain:", train_df.shape, " Test:", test_df.shape)
print("Saved:", LABELED_FILE.name, TRAIN_FILE.name, TEST_FILE.name)
print("STEP 4 COMPLETED SUCCESSFULLY")
