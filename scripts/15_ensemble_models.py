# ============================================================
# Song Mood Classification Project
# STEP 15 - Ensemble Learning
#
#   Voting   : Logistic Regression + Naive Bayes + calibrated SVM
#   Bagging  : Random Forest
#   Boosting : XGBoost (skipped automatically if not installed)
# ============================================================

import time
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from common import (
    MODELS_DIR, OUTPUTS_DIR, load_tfidf_data, evaluate_predictions
)

X_train, X_test, y_train, y_test = load_tfidf_data()
results = []


def train_and_report(name, model, file_name):
    start = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = evaluate_predictions(y_test, pred)
    metrics["Train time (s)"] = round(time.time() - start, 1)
    results.append({"Model": name, **metrics})
    if file_name.endswith(".json"):
        model.save_model(str(MODELS_DIR / file_name))   # portable format
    else:
        joblib.dump(model, MODELS_DIR / file_name, compress=3)
    print(f"{name:<28} accuracy={metrics['Accuracy']:.4f} "
          f"macro-F1={metrics['F1 (macro)']:.4f} "
          f"({metrics['Train time (s)']}s)")


print("=" * 70)
print("TRAINING ENSEMBLE MODELS")
print("=" * 70)

# --- 1. Soft voting -------------------------------------------------
voting = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(C=10, max_iter=2000, random_state=42)),
        ("nb", MultinomialNB(alpha=0.1)),
        ("svm", CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=42, max_iter=5000),
            method="sigmoid", cv=3)),
    ],
    voting="soft",
)
train_and_report("Voting (LR+NB+SVM)", voting, "voting_ensemble.pkl")

# --- 2. Bagging: Random Forest --------------------------------------
forest = RandomForestClassifier(
    n_estimators=300, n_jobs=-1, random_state=42)
train_and_report("Random Forest (Bagging)", forest, "random_forest.pkl")

# --- 3. Boosting: XGBoost (optional) --------------------------------
try:
    from xgboost import XGBClassifier

    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        tree_method="hist", n_jobs=-1, random_state=42,
        eval_metric="mlogloss")
    train_and_report("XGBoost (Boosting)", xgb, "xgboost.json")
except ImportError:
    print("XGBoost not installed - skipping (pip install xgboost).")

table = pd.DataFrame(results)
table.to_csv(OUTPUTS_DIR / "ensemble_results.csv", index=False)

print("\n" + table.round(4).to_string(index=False))
print("\nSTEP 15 COMPLETED SUCCESSFULLY")
