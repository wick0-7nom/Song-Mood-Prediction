# ============================================================
# Song Mood Classification Project
# STEP 9 - Train Linear SVM
# ============================================================

import joblib
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix
)
from sklearn.svm import LinearSVC

from common import (
    MODELS_DIR, OUTPUTS_DIR, load_tfidf_data, labels_for,
    evaluate_predictions
)

X_train, X_test, y_train, y_test = load_tfidf_data()

svm_model = LinearSVC(C=1.0, random_state=42, max_iter=5000)
svm_model.fit(X_train, y_train)
joblib.dump(svm_model, MODELS_DIR / "svm_model.pkl")
print("SVM trained and saved.")

labels = labels_for(svm_model)
y_pred = svm_model.predict(X_test)
metrics = evaluate_predictions(y_test, y_pred)

print("\n" + "=" * 60)
print("SVM MODEL PERFORMANCE")
print("=" * 60)
for key, value in metrics.items():
    print(f"{key:<22}: {value:.4f} ({value * 100:.2f}%)")

print("\nClassification report:")
print(classification_report(
    y_test, y_pred, labels=svm_model.classes_,
    target_names=labels, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=svm_model.classes_)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(
    OUTPUTS_DIR / "svm_confusion_matrix.csv")
pd.DataFrame([{"Model": "Linear SVM", **metrics}]).to_csv(
    OUTPUTS_DIR / "svm_metrics.csv", index=False)

print("STEP 9 COMPLETED SUCCESSFULLY")
