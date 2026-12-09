# ============================================================
# Song Mood Classification Project
# STEP 5b - Choose TF-IDF settings and model strength (C)
#
# 5-fold cross-validation on the TRAINING set only (the test
# set is never touched). The winning settings are the ones
# used in 05_feature_extraction.py and the training scripts.
# ============================================================

import warnings
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import DATASET_DIR, OUTPUTS_DIR

warnings.filterwarnings("ignore")

train = pd.read_csv(DATASET_DIR / "train.csv").dropna(subset=["Clean_Lyric"])
cv = StratifiedKFold(5, shuffle=True, random_state=42)

vectorizers = {
    "unigram 5000": dict(max_features=5000, min_df=2, max_df=0.95),
    "unigram 8000 sublinear": dict(max_features=8000, min_df=2,
                                   max_df=0.95, sublinear_tf=True),
    "1-2gram 10000 sublinear": dict(max_features=10000, min_df=2,
                                    max_df=0.95, sublinear_tf=True,
                                    ngram_range=(1, 2)),
}
classifiers = {
    "LogReg C=1": lambda: LogisticRegression(max_iter=2000),
    "LogReg C=10": lambda: LogisticRegression(C=10, max_iter=2000),
    "LinearSVC C=0.5": lambda: LinearSVC(C=0.5),
    "LinearSVC C=1": lambda: LinearSVC(C=1.0),
}

rows = []
for v_name, v_args in vectorizers.items():
    for c_name, make_clf in classifiers.items():
        pipe = make_pipeline(TfidfVectorizer(**v_args), make_clf())
        scores = cross_val_score(pipe, train["Clean_Lyric"],
                                 train["Mood_Encoded"], cv=cv,
                                 scoring="f1_macro", n_jobs=-1)
        rows.append({"Features": v_name, "Classifier": c_name,
                     "CV macro-F1": scores.mean(), "Std": scores.std()})
        print(f"{v_name:26} {c_name:16} {scores.mean():.4f} "
              f"(+/- {scores.std():.4f})")

table = pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False)
table.to_csv(OUTPUTS_DIR / "hyperparameter_tuning.csv", index=False)
print("\nBest combination:\n", table.iloc[0].to_string())
print("STEP 5b COMPLETED SUCCESSFULLY")
