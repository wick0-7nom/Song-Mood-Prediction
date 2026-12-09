# ==========================================
# Song Mood Classification Project
# STEP 3 - Data cleaning
#
# Keeps BOTH versions of every lyric:
#   Lyric_Raw   - lower-cased original text (used for labeling,
#                 so phrases such as "so happy" can still match)
#   Clean_Lyric - stop-words removed + lemmatised (model input)
# ==========================================

import pandas as pd

from common import DATASET_DIR, clean_text

df = pd.read_csv(DATASET_DIR / "songs_raw.csv")
print("=" * 60)
print("ORIGINAL SHAPE:", df.shape)

# unwanted columns
df = df.drop(columns=[c for c in ("Unnamed: 0",) if c in df.columns])

# missing / empty lyrics
df = df.dropna(subset=["Lyric"])
df = df[df["Lyric"].astype(str).str.strip() != ""]

# duplicates (same song text, not only identical rows)
before = len(df)
df = df.drop_duplicates(subset=["Artist", "Title", "Lyric"])
df = df.drop_duplicates(subset=["Lyric"])
print("Removed duplicate songs:", before - len(df))

# tidy titles (some start with an invisible zero-width character)
df["Title"] = (df["Title"].astype(str)
               .str.replace("\u200b", "", regex=False).str.strip())

print("Shape after removing missing values & duplicates:", df.shape)

print("\nCleaning lyrics... please wait")
df["Lyric_Raw"] = (df["Lyric"].astype(str).str.lower()
                   .str.replace("\u2019", "'", regex=False)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
df["Clean_Lyric"] = df["Lyric"].apply(clean_text)

df = df[df["Clean_Lyric"].str.split().str.len() >= 5]   # at least 5 words
print("Shape after removing very short lyrics:", df.shape)

# Remix / live / single versions of one song have (almost) the same
# words. If one version were in the training set and another in the
# test set, the test score would be inflated, so keep only one.
before = len(df)
df = df.drop_duplicates(subset=["Clean_Lyric"])
print("Removed alternate versions with identical cleaned lyrics:",
      before - len(df))
print("Final shape:", df.shape)

df.to_csv(DATASET_DIR / "songs_cleaned.csv", index=False)

print("\n" + "=" * 60)
print("EXAMPLE")
print("=" * 60)
print("ORIGINAL:\n", str(df["Lyric"].iloc[0])[:300])
print("\nCLEANED:\n", df["Clean_Lyric"].iloc[0][:300])
print("\nSTEP 3 COMPLETED SUCCESSFULLY  ->  dataset/songs_cleaned.csv")
