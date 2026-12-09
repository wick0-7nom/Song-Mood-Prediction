# ==========================================
# Song Mood Classification Project
# STEP 1 - Load and merge the dataset
#
# Case A: dataset/raw_csv/ holds one CSV per artist
#         -> they are merged into dataset/songs_raw.csv
# Case B: only dataset/songs_raw.csv exists (already merged)
#         -> it is simply checked and summarised
# ==========================================

import pandas as pd

from common import DATASET_DIR

RAW_FOLDER = DATASET_DIR / "raw_csv"
OUTPUT_FILE = DATASET_DIR / "songs_raw.csv"

print("=" * 50)
print("LOADING DATASET")
print("=" * 50)

csv_files = sorted(RAW_FOLDER.glob("*.csv")) if RAW_FOLDER.exists() else []

if csv_files:
    frames = []
    for path in csv_files:
        try:
            frame = pd.read_csv(path)
            frame["Source_File"] = path.name
            frames.append(frame)
            print(f"Read {path.name}: {len(frame)} rows")
        except Exception as error:
            print(f"Error reading {path.name}: {error}")
    songs_df = pd.concat(frames, ignore_index=True)
    songs_df.to_csv(OUTPUT_FILE, index=False)
    print("\nMerged dataset saved:", OUTPUT_FILE)
elif OUTPUT_FILE.exists():
    songs_df = pd.read_csv(OUTPUT_FILE)
    print("Using the existing merged file:", OUTPUT_FILE)
else:
    raise SystemExit("No dataset found. Put songs_raw.csv in dataset/ "
                     "or per-artist CSVs in dataset/raw_csv/.")

print("\nShape:", songs_df.shape)
print("Columns:", songs_df.columns.tolist())
print("\nFirst 5 rows:")
print(songs_df.head())
print("\nSTEP 1 COMPLETED SUCCESSFULLY")
