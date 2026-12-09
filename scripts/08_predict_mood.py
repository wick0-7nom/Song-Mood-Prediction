# ============================================================
# Song Mood Classification Project
# STEP 8 - Predict the mood of pasted lyrics (command line)
#
# Uses Logistic Regression. Run:  python 08_predict_mood.py
# ============================================================

import sys

from common import (
    MODELS_DIR, load_model, load_vectorizer, clean_text, labels_for,
    analyse_prediction
)

vectorizer = load_vectorizer()
# calibrated Logistic Regression if available (run 12_calibration.py)
if (MODELS_DIR / "logistic_calibrated.pkl").exists():
    model = load_model("logistic_calibrated.pkl")
else:
    model = load_model("logistic_regression.pkl")
labels = labels_for(model)

print("=" * 60)
print("SONG MOOD CLASSIFIER")
print("=" * 60)
print("\nEnter or paste song lyrics below.")
print("Type END on a new line when finished.\n")

lines = []
while True:
    try:
        line = input()
    except EOFError:
        break
    if line.strip().upper() == "END":
        break
    lines.append(line)

lyrics = " ".join(lines)

if not lyrics.strip():
    print("\nNo lyrics entered.")
    sys.exit()

cleaned = clean_text(lyrics)
if not cleaned.strip():
    print("\nNo usable words found after cleaning.")
    sys.exit()

# Warn when most words are unknown to the model
known = [w for w in cleaned.split() if w in vectorizer.vocabulary_]
print(f"\nWords the model knows: {len(known)} of {len(cleaned.split())}")
if not known:
    print("None of the words are in the model vocabulary - "
          "the prediction would be meaningless.")
    sys.exit()

probabilities = model.predict_proba(vectorizer.transform([cleaned]))[0]
best = int(probabilities.argmax())

print("\n" + "=" * 60)
print("FINAL PREDICTION")
print("=" * 60)
print(f"\nPredicted Mood: {labels[best]}")
print(f"Confidence    : {probabilities[best] * 100:.2f}%")

info = analyse_prediction(probabilities)
print(f"Margin        : {info['margin'] * 100:.2f}%  (gap to 2nd mood)")
print(f"Entropy       : {info['entropy']:.3f}  (0 = certain, 1 = unsure)")
print(f"Reliability   : {info['level']}")
for reason in info["reasons"]:
    print("  -", reason)

print("\nMood probabilities (highest first):")
for index in probabilities.argsort()[::-1]:
    print(f"{labels[index]:<12}: {probabilities[index] * 100:6.2f}%")
