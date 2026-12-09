# ==========================================
# Song Mood Classification Project
# STEP 2 - Dataset exploration (with charts)
# ==========================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import DATASET_DIR, OUTPUTS_DIR

df = pd.read_csv(DATASET_DIR / "songs_raw.csv")

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate Artist+Title+Lyric:",
      df.duplicated(subset=["Artist", "Title", "Lyric"]).sum())
print("Number of artists:", df["Artist"].nunique())
print("Total songs:", len(df))
print("\nTop 10 artists:\n", df["Artist"].value_counts().head(10))

df["Lyric_Length"] = df["Lyric"].fillna("").astype(str).str.len()
df["Word_Count"] = df["Lyric"].fillna("").astype(str).str.split().str.len()

print("\nLyric length (characters):")
print(df["Lyric_Length"].describe().round(1))
print("\nEmpty lyrics:", (df["Lyric_Length"] == 0).sum())

# --- charts ------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df["Artist"].value_counts().head(10)[::-1].plot.barh(ax=axes[0])
axes[0].set_title("Top 10 artists by number of songs")
df["Word_Count"].clip(upper=1500).plot.hist(bins=50, ax=axes[1])
axes[1].set_title("Words per song")
axes[1].set_xlabel("Words (clipped at 1500)")
fig.tight_layout()
fig.savefig(OUTPUTS_DIR / "dataset_overview.png", dpi=150)
plt.close(fig)

print("\nSaved: outputs/dataset_overview.png")
print("STEP 2 COMPLETED SUCCESSFULLY")
