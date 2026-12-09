# ============================================================
# Song Mood Classification Project
# STEP 11 - LIME explanation (command line)
#
# Uses the calibrated SVM if 12_calibration.py has been run,
# otherwise falls back to the plain Linear SVM (softmax scores).
# ============================================================

import numpy as np
from scipy.special import softmax
from lime.lime_text import LimeTextExplainer

from common import (
    OUTPUTS_DIR, MODELS_DIR, load_model, load_vectorizer,
    clean_text, labels_for
)

vectorizer = load_vectorizer()

if (MODELS_DIR / "svm_calibrated.pkl").exists():
    model = load_model("svm_calibrated.pkl")
    USE_PROBA = True
    print("Using calibrated SVM (real probabilities).")
else:
    model = load_model("svm_model.pkl")
    USE_PROBA = False
    print("Using plain SVM (softmax scores are NOT calibrated).")

class_names = labels_for(model)


def predict_probabilities(text_list):
    features = vectorizer.transform([clean_text(t) for t in text_list])
    if USE_PROBA:
        return model.predict_proba(features)
    return softmax(model.decision_function(features), axis=1)


print("\nEnter song lyrics below. Type END on a new line when finished.\n")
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
if not clean_text(lyrics).strip():
    print("No usable words found.")
    raise SystemExit

probabilities = predict_probabilities([lyrics])[0]
predicted_index = int(np.argmax(probabilities))
print("\nPredicted Mood:", class_names[predicted_index])
for index in probabilities.argsort()[::-1]:
    print(f"{class_names[index]:<12}: {probabilities[index] * 100:.2f}%")

explainer = LimeTextExplainer(class_names=class_names, random_state=42)
explanation = explainer.explain_instance(
    lyrics, predict_probabilities,
    labels=[predicted_index], num_features=10, num_samples=1000)

print("\nWords influencing the prediction "
      "(+ supports, - opposes):\n")
for word, weight in explanation.as_list(label=predicted_index):
    print(f"{word:<20}: {weight * 100:+.2f}%")

out = OUTPUTS_DIR / "lime_explanation.html"
explanation.save_to_file(str(out))
print("\nLIME visualization saved:", out)
