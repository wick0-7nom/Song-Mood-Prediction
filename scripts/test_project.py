# ============================================================
# Song Mood Classification Project
# test_project.py - automatic check of EVERY feature
#
#   py test_project.py
#
# Prints PASS / FAIL for each check and a summary at the end.
# Run it after run_all.py has finished.
# ============================================================

import sys
import traceback

import numpy as np
import pandas as pd

from common import (
    DATASET_DIR, MODELS_DIR, OUTPUTS_DIR, CLASS_LABELS, NUM_CLASSES,
    clean_text, load_model, load_vectorizer, load_tfidf_data, labels_for,
    analyse_prediction, entropy_normalised, prediction_margin,
    expected_calibration_error,
)

results = []


def check(name, function):
    try:
        message = function()
        results.append((True, name))
        print(f"  PASS  {name}" + (f"  ({message})" if message else ""))
    except Exception as error:
        results.append((False, name))
        print(f"  FAIL  {name}  -> {error}")
        if "-v" in sys.argv:
            traceback.print_exc()


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ------------------------------------------------------------
section("1. FILES")
# ------------------------------------------------------------

def need(folder, names):
    missing = [n for n in names if not (folder / n).exists()]
    assert not missing, f"missing: {missing}"

check("dataset files", lambda: need(DATASET_DIR, [
    "songs_raw.csv", "songs_cleaned.csv", "songs_labeled.csv",
    "train.csv", "test.csv"]))
check("model files", lambda: need(MODELS_DIR, [
    "tfidf_vectorizer.pkl", "X_train_tfidf.npz", "X_test_tfidf.npz",
    "y_train.csv", "y_test.csv", "logistic_regression.pkl",
    "naive_bayes.pkl", "svm_model.pkl", "logistic_calibrated.pkl",
    "svm_calibrated.pkl", "voting_ensemble.pkl", "random_forest.pkl",
    "xgboost.json"]))
check("output files (tables and plots)", lambda: need(OUTPUTS_DIR, [
    "dataset_overview.png", "model_comparison_final.csv",
    "model_comparison_final.png", "calibration_results.csv",
    "calibration_reliability.png", "uncertainty_results.csv",
    "uncertainty_analysis.png", "shap_global_importance.png",
    "shap_global_words.csv", "shap_local_example.png",
    "ensemble_results.csv", "keyword_ablation.csv",
    "logistic_regression_confusion_matrix.png"]))

# ------------------------------------------------------------
section("2. DATA AND LABELS")
# ------------------------------------------------------------

train = pd.read_csv(DATASET_DIR / "train.csv")
test = pd.read_csv(DATASET_DIR / "test.csv")


def labels_ok():
    for name, df in (("train", train), ("test", test)):
        assert sorted(df["Mood_Encoded"].unique()) == list(range(NUM_CLASSES)), \
            f"{name} does not contain all {NUM_CLASSES} moods"
        assert df["Clean_Lyric"].notna().all(), f"{name} has empty lyrics"
    return f"{len(train)} train / {len(test)} test, 8 moods each"


def no_leak():
    overlap = set(train["Clean_Lyric"]) & set(test["Clean_Lyric"])
    assert not overlap, f"{len(overlap)} identical lyrics in train AND test"

def balanced():
    smallest = train["Mood_Encoded"].value_counts().min()
    assert smallest >= 100, f"smallest class has only {smallest} songs"
    return f"smallest class: {smallest} training songs"

check("train/test contain all 8 moods", labels_ok)
check("no identical lyric in both train and test", no_leak)
check("every mood has enough training songs", balanced)

# ------------------------------------------------------------
section("3. TEXT CLEANING")
# ------------------------------------------------------------

def cleaning():
    out = clean_text("I'm SO happy!!! Visit http://x.com 123 times, dancing")
    assert out == out.lower() and "http" not in out and "123" not in out
    assert "so" not in out.split(), "stop-words not removed"
    return f'"{out}"'

check("clean_text removes URLs, numbers, stop-words", cleaning)
check("clean_text handles empty / symbols only",
      lambda: (clean_text("") == "" and clean_text("!!! ???") == "") or 1/0)

# ------------------------------------------------------------
section("4. MODELS LOAD AND PREDICT")
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = load_tfidf_data()
vectorizer = load_vectorizer()
MODEL_FILES = {
    "Naive Bayes": ("naive_bayes.pkl", 0.50),
    "Logistic Regression": ("logistic_regression.pkl", 0.65),
    "Linear SVM": ("svm_model.pkl", 0.65),
    "LR temperature-scaled": ("logistic_calibrated.pkl", 0.65),
    "SVM calibrated": ("svm_calibrated.pkl", 0.65),
    "Voting ensemble": ("voting_ensemble.pkl", 0.60),
    "Random Forest": ("random_forest.pkl", 0.55),
    "XGBoost": ("xgboost.json", 0.60),
}
loaded = {}


def model_check(file_name, minimum):
    def run():
        model = load_model(file_name)
        loaded[file_name] = model
        pred = model.predict(X_test)
        accuracy = float((np.asarray(pred) == np.asarray(y_test)).mean())
        assert accuracy >= minimum, \
            f"accuracy {accuracy:.3f} is below the expected {minimum}"
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            assert probs.shape == (X_test.shape[0], NUM_CLASSES)
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), \
                "probabilities do not sum to 1"
        return f"accuracy {accuracy * 100:.1f}%"
    return run

for display, (file_name, minimum) in MODEL_FILES.items():
    check(f"{display}: loads, predicts, valid probabilities",
          model_check(file_name, minimum))

# ------------------------------------------------------------
section("5. PREDICTION ON NEW LYRICS")
# ------------------------------------------------------------

SAMPLES = {
    "Sad": "tears in my eyes I am all alone my heart is broken I miss you goodbye cry sorrow",
    "Romantic": "baby kiss me hold me close I love you my heart is yours forever darling",
    "Nostalgic": "remember when we were young those good old days back then childhood memories yesterday",
    "Angry": "I hate you shut up I am so mad full of rage fight you liar damn hell revenge",
    "Relaxing": "close your eyes breathe slow peaceful calm gentle quiet sleep soft dream drift away",
    "Hopeful": "I believe tomorrow will be better never give up keep the faith hope rise light someday",
    "Energetic": "turn it up dance all night party jump loud crazy club beat tonight let's go wild",
    "Happy": "so happy smile laugh joy sunshine good time celebrate fun cheerful wonderful",
}

def sample_predictions():
    model = loaded.get("logistic_calibrated.pkl") or load_model("logistic_calibrated.pkl")
    labels = labels_for(model)
    right = 0
    lines = []
    for expected, lyric in SAMPLES.items():
        probs = model.predict_proba(vectorizer.transform([clean_text(lyric)]))[0]
        got = labels[int(probs.argmax())]
        right += got == expected
        lines.append(f"{expected}->{got}")
    print("        " + ", ".join(lines))
    assert right >= 6, f"only {right}/8 clear sample lyrics were classified correctly"
    return f"{right}/8 correct"

check("8 clear sample lyrics get the right mood (at least 6/8)", sample_predictions)

def unknown_words():
    known = [w for w in clean_text("zzzqx qwrtp").split()
             if w in vectorizer.vocabulary_]
    assert known == [], "nonsense words should not be in the vocabulary"

check("nonsense words are unknown to the model", unknown_words)

# ------------------------------------------------------------
section("6. CALIBRATION")
# ------------------------------------------------------------

def calibration():
    raw, cal = loaded["logistic_regression.pkl"], loaded["logistic_calibrated.pkl"]
    e_raw = expected_calibration_error(y_test, raw.predict_proba(X_test), raw.classes_)
    e_cal = expected_calibration_error(y_test, cal.predict_proba(X_test), cal.classes_)
    assert e_cal < e_raw, f"calibrated ECE {e_cal:.3f} not lower than raw {e_raw:.3f}"
    return f"ECE {e_raw:.3f} -> {e_cal:.3f}"

check("temperature scaling lowers the calibration error", calibration)

# ------------------------------------------------------------
section("7. UNCERTAINTY")
# ------------------------------------------------------------

def uncertainty_math():
    uniform = np.full(NUM_CLASSES, 1 / NUM_CLASSES)
    sure = np.array([0.97] + [0.03 / 7] * 7)
    assert abs(float(entropy_normalised(uniform)) - 1.0) < 1e-6
    assert float(entropy_normalised(sure)) < 0.25
    assert abs(float(prediction_margin(np.array([0.6, 0.3, 0.1]))) - 0.3) < 1e-9
    assert analyse_prediction(uniform)["level"] == "High uncertainty"
    assert analyse_prediction(sure)["level"] == "Low uncertainty"

check("entropy / margin / warning levels behave correctly", uncertainty_math)

def uncertainty_useful():
    df = pd.read_csv(OUTPUTS_DIR / "uncertainty_results.csv")
    right = df.loc[df["Correct"], "Confidence"].mean()
    wrong = df.loc[~df["Correct"], "Confidence"].mean()
    assert right > wrong + 0.1, "confidence does not separate right from wrong"
    return f"confidence {right:.2f} (right) vs {wrong:.2f} (wrong)"

check("confidence is higher for correct than for wrong predictions", uncertainty_useful)

# ------------------------------------------------------------
section("8. EXPLAINABILITY (LIME and SHAP)")
# ------------------------------------------------------------

def lime_test():
    from lime.lime_text import LimeTextExplainer
    model = load_model("logistic_calibrated.pkl")
    labels = labels_for(model)
    explainer = LimeTextExplainer(class_names=labels, random_state=42)
    text = SAMPLES["Sad"]
    probs = model.predict_proba(vectorizer.transform([clean_text(text)]))[0]
    best = int(probs.argmax())
    exp = explainer.explain_instance(
        text, lambda t: model.predict_proba(
            vectorizer.transform([clean_text(x) for x in t])),
        labels=[best], num_features=8, num_samples=300)
    items = exp.as_list(label=best)
    assert len(items) >= 5, "LIME returned too few words"
    return "top words: " + ", ".join(w for w, _ in items[:4])

check("LIME produces word explanations", lime_test)

def shap_test():
    df = pd.read_csv(OUTPUTS_DIR / "shap_global_words.csv")
    assert set(df["Mood"]) == set(CLASS_LABELS), "SHAP results missing moods"
    return f"{len(df)} word rows for {df['Mood'].nunique()} moods"

check("SHAP results cover all 8 moods", shap_test)

# ------------------------------------------------------------
section("9. FINAL COMPARISON TABLE")
# ------------------------------------------------------------

def comparison():
    df = pd.read_csv(OUTPUTS_DIR / "model_comparison_final.csv")
    assert len(df) >= 7, "expected all models in the comparison"
    assert df["Accuracy"].between(0.3, 1.0).all()
    best = df.sort_values("F1 (macro)", ascending=False).iloc[0]
    return f"best: {best['Model']} ({best['Accuracy'] * 100:.1f}%)"

check("comparison table lists all models with sane scores", comparison)

# ------------------------------------------------------------
section("10. STREAMLIT APP (runs the real app code)")
# ------------------------------------------------------------

def app_test():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=240).run()
    assert not at.exception, f"app crashed on load: {at.exception}"
    options = list(at.sidebar.selectbox[0].options)
    at.text_area[0].set_value(SAMPLES["Sad"]).run()
    bad = []
    for option in options:
        at.sidebar.selectbox[0].select(option).run()
        [b for b in at.button if b.label == "Predict mood"][0].click().run()
        if at.exception or not [s for s in at.subheader if "Predicted mood" in s.value]:
            bad.append(option)
    assert not bad, f"these models failed in the app: {bad}"
    return f"{len(options)} models work in the app"

check("app loads and predicts with every model (incl. LIME)", app_test)

def app_empty():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=120).run()
    at.text_area[0].set_value("zzzqx qwrtp").run()
    [b for b in at.button if b.label == "Predict mood"][0].click().run()
    assert not at.exception, "app crashed on nonsense input"
    assert len(at.warning) >= 1, "no warning shown for unknown words"

check("app shows a warning (no crash) for nonsense input", app_empty)

# ------------------------------------------------------------
passed = sum(ok for ok, _ in results)
print("\n" + "=" * 70)
print(f"RESULT: {passed} of {len(results)} checks passed")
print("=" * 70)
if passed != len(results):
    print("Failed checks:")
    for ok, name in results:
        if not ok:
            print("  -", name)
    print("\nRe-run with  py test_project.py -v  to see details.")
    sys.exit(1)
print("Everything works.")
