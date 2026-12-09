
# ============================================================
# Song Mood Classification Project
# STEP 4B - Review Generated Mood Labels
# ============================================================

import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"

OUTPUTS_DIR = PROJECT_DIR / "outputs"

OUTPUTS_DIR.mkdir(exist_ok=True)

FILE_PATH = DATASET_DIR / "songs_labeled.csv"


# ============================================================
# 2. LOAD LABELED DATASET
# ============================================================

df = pd.read_csv(FILE_PATH)

print("=" * 70)
print("MOOD LABEL REVIEW")
print("=" * 70)

print("Dataset Shape:", df.shape)


# ============================================================
# 3. SELECT SAMPLE SONGS FROM EACH MOOD
# ============================================================

moods = [
    "Happy",
    "Sad",
    "Energetic",
    "Relaxing",
    "Romantic",
    "Angry",
    "Nostalgic",
    "Hopeful"
]

review_samples = []

for mood in moods:

    mood_df = df[df["Mood"] == mood]

    sample = mood_df.sample(
        n=min(3, len(mood_df)),
        random_state=42
    )

    review_samples.append(sample)


# ============================================================
# 4. COMBINE SAMPLES
# ============================================================

review_df = pd.concat(
    review_samples,
    ignore_index=True
)


# ============================================================
# 5. DISPLAY SONG EXAMPLES
# ============================================================

for mood in moods:

    print("\n")
    print("=" * 70)
    print("MOOD:", mood)
    print("=" * 70)

    mood_samples = review_df[
        review_df["Mood"] == mood
    ]

    for _, row in mood_samples.iterrows():

        print("\nArtist:", row["Artist"])

        print("Title:", row["Title"])

        print("Mood Score:", row["Top_Score"])

        print("Cleaned Lyrics:")

        print(
            str(row["Clean_Lyric"])[:350]
        )

        print("-" * 50)


# ============================================================
# 6. SAVE REVIEW SAMPLES
# ============================================================

output_file = OUTPUTS_DIR / "mood_label_review.csv"

review_df.to_csv(
    output_file,
    index=False
)

print("\n")
print("=" * 70)
print("MOOD REVIEW SAMPLES SAVED")
print("=" * 70)

print(output_file)

print("\nTotal reviewed songs:", len(review_df))
