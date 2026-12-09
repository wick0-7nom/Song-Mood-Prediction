# ============================================================
# Song Mood Classification Project
# run_all.py - run the complete pipeline in the right order
#
#   python run_all.py            (from the scripts folder)
# Then start the app:  streamlit run app.py
# ============================================================

import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    "download_nltk.py",
    "01_load_dataset.py",
    "02_data_exploration.py",
    "03_clean_dataset.py",
    "04_generate_labels.py",
    "04_review_labels.py",
    "05b_tune_models.py",
    "05_feature_extraction.py",
    "06_train_models.py",
    "07_evaluate_models.py",
    "09_train_svm.py",
    "12_calibration.py",
    "13_uncertainty.py",
    "14_shap_explanation.py",
    "15_ensemble_models.py",
    "16_final_comparison.py",
    "17_keyword_ablation.py",
]

folder = Path(__file__).resolve().parent
for step in STEPS:
    print(f"\n>>> {step}")
    start = time.time()
    result = subprocess.run([sys.executable, str(folder / step)],
                            cwd=folder)
    if result.returncode != 0:
        sys.exit(f"\nStopped: {step} failed (see the error above).")
    print(f"    done in {time.time() - start:.0f}s")

print("\nAll steps finished. Start the app with:  streamlit run app.py")
print("Optional: 08_predict_mood.py and 11_lime_explanation.py are "
      "interactive (they ask you to paste lyrics).")
