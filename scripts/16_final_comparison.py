# ============================================================
# Song Mood Classification Project
# STEP 16 - Final comparison of ALL models
#
# Replaces 10_compare_models.py (which used hard-coded numbers).
# Every number here is computed from the saved models on the
# same test set.
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import log_loss

from common import (
    MODELS_DIR, OUTPUTS_DIR, load_tfidf_data, load_model,
    evaluate_predictions, expected_calibration_error, multiclass_brier
)

_, X_test, _, y_test = load_tfidf_data()

MODEL_FILES = {
    "Naive Bayes": "naive_bayes.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Logistic Regression (temperature-scaled)": "logistic_calibrated.pkl",
    "Logistic Regression (sigmoid)": "logistic_sigmoid.pkl",
    "Linear SVM": "svm_model.pkl",
    "Linear SVM (calibrated)": "svm_calibrated.pkl",
    "Voting Ensemble": "voting_ensemble.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.json",
}

rows = []
for name, file_name in MODEL_FILES.items():
    if not (MODELS_DIR / file_name).exists():
        print(f"Skipping {name} ({file_name} not found)")
        continue

    model = load_model(file_name)
    pred = model.predict(X_test)
    row = {"Model": name, **evaluate_predictions(y_test, pred)}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        classes = model.classes_
        row["ECE"] = expected_calibration_error(y_test, probs, classes)
        row["Brier"] = multiclass_brier(y_test, probs, classes)
        row["Log loss"] = log_loss(y_test, probs, labels=classes)
    rows.append(row)

table = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False)
table.to_csv(OUTPUTS_DIR / "model_comparison_final.csv", index=False)

print("\n" + "=" * 90)
print("FINAL MODEL COMPARISON (sorted by macro F1)")
print("=" * 90)
print(table.round(4).to_string(index=False))

best = table.iloc[0]
print(f"\nBest model by macro F1: {best['Model']} "
      f"(accuracy {best['Accuracy'] * 100:.2f}%, "
      f"macro F1 {best['F1 (macro)'] * 100:.2f}%)")

ax = table.set_index("Model")[
    ["Accuracy", "F1 (weighted)", "F1 (macro)"]
].plot.barh(figsize=(9, 6))
ax.set_xlabel("Score")
ax.set_title("Model comparison")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "model_comparison_final.png", dpi=150)
plt.close()

print("STEP 16 COMPLETED SUCCESSFULLY")
