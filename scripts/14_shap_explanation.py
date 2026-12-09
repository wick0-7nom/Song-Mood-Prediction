# ============================================================
# Song Mood Classification Project
# STEP 14 - SHAP Explainability (Logistic Regression)
#
# Global: which words matter most for each mood
# Local : which words pushed ONE song towards its mood
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import (
    OUTPUTS_DIR, load_tfidf_data, load_vectorizer, load_model,
    labels_for
)

SAMPLE_SIZE = 500        # songs explained (keeps it fast)
BACKGROUND_SIZE = 300    # reference songs for the explainer

X_train, X_test, _, y_test = load_tfidf_data()
vectorizer = load_vectorizer()
feature_names = np.array(vectorizer.get_feature_names_out())

model = load_model("logistic_regression.pkl")
labels = labels_for(model)
n_classes = len(labels)

rng = np.random.RandomState(42)
bg_idx = rng.choice(X_train.shape[0], min(BACKGROUND_SIZE, X_train.shape[0]),
                    replace=False)
ex_idx = rng.choice(X_test.shape[0], min(SAMPLE_SIZE, X_test.shape[0]),
                    replace=False)

background = X_train[bg_idx].toarray()
samples = X_test[ex_idx].toarray()

print("Computing SHAP values...")
explainer = shap.LinearExplainer(model, background)
raw = explainer.shap_values(samples)

# Different SHAP versions return a list or a 3-D array.
# Normalise to shape (classes, samples, features).
if isinstance(raw, list):
    shap_values = np.stack(raw, axis=0)
else:
    raw = np.asarray(raw)
    shap_values = np.transpose(raw, (2, 0, 1)) if raw.ndim == 3 \
        else raw[None, ...]

# ------------------------------------------------------------
# Global importance
# ------------------------------------------------------------

mean_abs = np.abs(shap_values).mean(axis=1)      # (classes, features)

print("\n" + "=" * 70)
print("TOP 10 WORDS PER MOOD (mean |SHAP|)")
print("=" * 70)

rows = []
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for c, ax in zip(range(n_classes), axes.ravel()):
    top = mean_abs[c].argsort()[::-1][:10]
    words = feature_names[top]
    print(f"\n{labels[c]}: {', '.join(words)}")
    for w, v in zip(words, mean_abs[c][top]):
        rows.append({"Mood": labels[c], "Word": w, "Mean |SHAP|": v})
    ax.barh(words[::-1], mean_abs[c][top][::-1])
    ax.set_title(labels[c])
fig.suptitle("Global SHAP word importance per mood")
fig.tight_layout()
fig.savefig(OUTPUTS_DIR / "shap_global_importance.png", dpi=150)
plt.close(fig)
pd.DataFrame(rows).to_csv(OUTPUTS_DIR / "shap_global_words.csv", index=False)

# ------------------------------------------------------------
# Local explanation of one song
# ------------------------------------------------------------

i = 0
pred_class = int(model.predict(samples[i:i + 1])[0])
class_pos = list(model.classes_).index(pred_class)
contrib = shap_values[class_pos, i]
active = np.nonzero(samples[i])[0]
order = active[np.argsort(np.abs(contrib[active]))[::-1][:10]]

print("\n" + "=" * 70)
print(f"LOCAL EXPLANATION - predicted {labels[class_pos]}")
print("=" * 70)
for j in order:
    print(f"{feature_names[j]:<20}: {contrib[j]:+.4f}")

fig, ax = plt.subplots(figsize=(7, 5))
vals = contrib[order][::-1]
ax.barh(feature_names[order][::-1], vals,
        color=["tab:green" if v > 0 else "tab:red" for v in vals])
ax.set_title(f"Local SHAP - predicted {labels[class_pos]}")
fig.tight_layout()
fig.savefig(OUTPUTS_DIR / "shap_local_example.png", dpi=150)
plt.close(fig)

print("\nSaved SHAP plots and CSV to outputs/")
print("STEP 14 COMPLETED SUCCESSFULLY")
