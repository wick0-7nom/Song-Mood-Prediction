# ============================================================
# Song Mood Classification Project
# STEP 12 - Probability Calibration
#
# A model that says "80% sure" should be right about 80% of
# the time. Here we measure that (ECE, Brier score, log loss)
# and improve it with sigmoid (Platt) calibration.
#
# Also gives the Linear SVM real probabilities.
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.svm import LinearSVC

from sklearn.model_selection import cross_val_predict

from common import (
    MODELS_DIR, OUTPUTS_DIR, load_tfidf_data, evaluate_predictions,
    multiclass_brier, expected_calibration_error,
    TemperatureScaledModel, fit_temperature
)

X_train, X_test, y_train, y_test = load_tfidf_data()

# ------------------------------------------------------------
# Models: calibrated versions use 5-fold cross-validation on the
# TRAINING data only, so the test set stays untouched.
# ------------------------------------------------------------

logistic_raw = joblib.load(MODELS_DIR / "logistic_regression.pkl")

print("Calibrating Logistic Regression - sigmoid (5-fold)...")
logistic_sigmoid = CalibratedClassifierCV(
    LogisticRegression(C=10, max_iter=2000, random_state=42),
    method="sigmoid", cv=5)
logistic_sigmoid.fit(X_train, y_train)

print("Calibrating Logistic Regression - temperature scaling...")
oof = cross_val_predict(
    LogisticRegression(C=10, max_iter=2000, random_state=42),
    X_train, y_train, cv=5, method="predict_proba")
temperature = fit_temperature(oof, y_train, logistic_raw.classes_)
print(f"Learned temperature T = {temperature:.3f} "
      f"({'sharpens' if temperature < 1 else 'softens'} probabilities)")
logistic_cal = TemperatureScaledModel(logistic_raw, temperature)

print("Calibrating Linear SVM (5-fold)...")
svm_cal = CalibratedClassifierCV(
    LinearSVC(C=1.0, random_state=42, max_iter=5000),
    method="sigmoid", cv=5)
svm_cal.fit(X_train, y_train)

joblib.dump(logistic_cal, MODELS_DIR / "logistic_calibrated.pkl")
joblib.dump(logistic_sigmoid, MODELS_DIR / "logistic_sigmoid.pkl")
joblib.dump(svm_cal, MODELS_DIR / "svm_calibrated.pkl")

candidates = {
    "Logistic Regression (raw)": logistic_raw,
    "Logistic Regression (sigmoid)": logistic_sigmoid,
    "Logistic Regression (temperature-scaled)": logistic_cal,
    "Linear SVM (calibrated)": svm_cal,
}

rows = []
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

for name, model in candidates.items():
    probs = model.predict_proba(X_test)
    classes = model.classes_
    pred = classes[probs.argmax(axis=1)]

    row = {
        "Model": name,
        "Accuracy": evaluate_predictions(y_test, pred)["Accuracy"],
        "ECE": expected_calibration_error(y_test, probs, classes),
        "Brier": multiclass_brier(y_test, probs, classes),
        "Log loss": log_loss(y_test, probs, labels=classes),
        "Mean confidence": float(probs.max(axis=1).mean()),
    }
    rows.append(row)

    # reliability curve (top-label)
    confidence = probs.max(axis=1)
    correct = (pred == np.asarray(y_test)).astype(float)
    edges = np.linspace(0, 1, 11)
    xs, ys = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.sum() >= 10:
            xs.append(confidence[mask].mean())
            ys.append(correct[mask].mean())
    ax.plot(xs, ys, marker="o", label=name)

ax.set_xlabel("Mean predicted confidence")
ax.set_ylabel("Actual accuracy")
ax.set_title("Reliability diagram")
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUTS_DIR / "calibration_reliability.png", dpi=150)
plt.close(fig)

result = pd.DataFrame(rows)
result.to_csv(OUTPUTS_DIR / "calibration_results.csv", index=False)

print("\n" + "=" * 70)
print("CALIBRATION RESULTS  (lower ECE / Brier / log loss = better)")
print("=" * 70)
print(result.round(4).to_string(index=False))
print("\nSaved: models/logistic_calibrated.pkl, models/svm_calibrated.pkl")
print("Saved: outputs/calibration_reliability.png, calibration_results.csv")
print("STEP 12 COMPLETED SUCCESSFULLY")
