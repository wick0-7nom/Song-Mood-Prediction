# ============================================================
# Song Mood Classification Project
# STEP 7 - Evaluate Logistic Regression and Naive Bayes
# ============================================================

import matplotlib
matplotlib.use("Agg")           # save figures without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

from common import (
    OUTPUTS_DIR, load_tfidf_data, load_model, labels_for,
    evaluate_predictions
)

_, X_test, _, y_test = load_tfidf_data()

models = {
    "Logistic Regression": load_model("logistic_regression.pkl"),
    "Multinomial Naive Bayes": load_model("naive_bayes.pkl"),
}

rows = []

for name, model in models.items():
    labels = labels_for(model)
    pred = model.predict(X_test)
    metrics = evaluate_predictions(y_test, pred)
    rows.append({"Model": name, **metrics})

    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)
    for key, value in metrics.items():
        print(f"{key:<22}: {value:.4f} ({value * 100:.2f}%)")

    print("\nClassification report:")
    print(classification_report(
        y_test, pred, labels=model.classes_,
        target_names=labels, zero_division=0))

    cm = confusion_matrix(y_test, pred, labels=model.classes_)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"{name} - Confusion Matrix")
    fig.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_confusion_matrix.png"
    fig.savefig(OUTPUTS_DIR / file_name, dpi=150)
    plt.close(fig)

comparison = pd.DataFrame(rows)
comparison.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(comparison.to_string(index=False))
print("\nSTEP 7 COMPLETED SUCCESSFULLY")
