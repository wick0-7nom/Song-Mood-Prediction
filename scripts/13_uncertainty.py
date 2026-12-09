# ============================================================
# Song Mood Classification Project
# STEP 13 - Uncertainty Estimation
#
# Measures for every prediction:
#   confidence  = highest probability
#   margin      = top-1 probability minus top-2 probability
#   entropy     = how spread out the probabilities are (0..1)
# and checks that they really separate right from wrong answers.
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    OUTPUTS_DIR, load_tfidf_data, load_model, MOOD_NAMES,
    entropy_normalised, prediction_margin, uncertainty_level
)

_, X_test, _, y_test = load_tfidf_data()
y_test = np.asarray(y_test)

model = load_model("logistic_calibrated.pkl")
probs = model.predict_proba(X_test)
pred = model.classes_[probs.argmax(axis=1)]
correct = pred == y_test

confidence = probs.max(axis=1)
margin = prediction_margin(probs)
entropy = entropy_normalised(probs)

levels = [uncertainty_level(c, m, e)[0]
          for c, m, e in zip(confidence, margin, entropy)]

df = pd.DataFrame({
    "True mood": [MOOD_NAMES[int(v)] for v in y_test],
    "Predicted mood": [MOOD_NAMES[int(v)] for v in pred],
    "Correct": correct,
    "Confidence": confidence,
    "Margin": margin,
    "Entropy": entropy,
    "Uncertainty level": levels,
})
df.to_csv(OUTPUTS_DIR / "uncertainty_results.csv", index=False)

print("=" * 70)
print("AVERAGE UNCERTAINTY: correct vs wrong predictions")
print("=" * 70)
print(df.groupby("Correct")[["Confidence", "Margin", "Entropy"]]
      .mean().round(4))

print("\n" + "=" * 70)
print("ACCURACY BY UNCERTAINTY LEVEL")
print("=" * 70)
by_level = df.groupby("Uncertainty level")["Correct"].agg(
    Songs="count", Accuracy="mean")
by_level["Share of songs"] = by_level["Songs"] / len(df)
print(by_level.round(4))

print("\n" + "=" * 70)
print("SELECTIVE PREDICTION  (answer only when confident enough)")
print("=" * 70)
rows = []
for threshold in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    mask = confidence >= threshold
    if mask.sum():
        rows.append({
            "Min confidence": threshold,
            "Coverage": mask.mean(),
            "Accuracy on answered": correct[mask].mean(),
        })
selective = pd.DataFrame(rows)
print(selective.round(4).to_string(index=False))
selective.to_csv(OUTPUTS_DIR / "selective_prediction.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(entropy[correct], bins=30, alpha=0.6, label="Correct")
axes[0].hist(entropy[~correct], bins=30, alpha=0.6, label="Wrong")
axes[0].set_xlabel("Normalised entropy")
axes[0].set_ylabel("Songs")
axes[0].set_title("Entropy: correct vs wrong")
axes[0].legend()

axes[1].plot(selective["Coverage"], selective["Accuracy on answered"],
             marker="o")
axes[1].set_xlabel("Coverage (share of songs answered)")
axes[1].set_ylabel("Accuracy on answered songs")
axes[1].set_title("Accuracy vs coverage")
fig.tight_layout()
fig.savefig(OUTPUTS_DIR / "uncertainty_analysis.png", dpi=150)
plt.close(fig)

print("\nTip: if 'Low uncertainty' accuracy is not clearly higher than "
      "'High uncertainty', adjust the thresholds in common.py.")
print("STEP 13 COMPLETED SUCCESSFULLY")
