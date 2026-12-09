# ============================================================
# Song Mood Classification Project
# STEP 17 - Keyword-leakage check (honesty test)
#
# The mood labels were created from a keyword lexicon, so a model
# could score well just by re-discovering those keywords.
# Here we REMOVE every lexicon word (and its inflections) from the
# vocabulary and train again. If accuracy stays well above chance
# (12.5% for 8 classes), the model learned real wording patterns
# beyond the labeling rules.
# ============================================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from common import DATASET_DIR, OUTPUTS_DIR, evaluate_predictions
from mood_lexicon import MOOD_LEXICON

train = pd.read_csv(DATASET_DIR / "train.csv").dropna(subset=["Clean_Lyric"])
test = pd.read_csv(DATASET_DIR / "test.csv").dropna(subset=["Clean_Lyric"])

# every single-word lexicon entry + words inside phrases
lexicon_words = set()
for rules in MOOD_LEXICON.values():
    for key in ("strong", "medium", "weak"):
        lexicon_words.update(rules[key])
    for phrase in rules["phrases"]:
        lexicon_words.update(phrase.replace("'", "").split())


def word_forms(token):
    forms = {token}
    for suffix in ("ies", "es", "s", "ing", "ed", "e"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            forms.add(token[:-len(suffix)])
            forms.add(token[:-len(suffix)] + "e")
    return forms


def is_lexicon_word(token):
    return bool(word_forms(token) & lexicon_words)


def remove_lexicon(text):
    return " ".join(w for w in text.split() if not is_lexicon_word(w))


rows = []
for variant, transform in (("All words (normal)", lambda t: t),
                           ("Lexicon words removed", remove_lexicon)):
    X_train = train["Clean_Lyric"].apply(transform)
    X_test = test["Clean_Lyric"].apply(transform)
    vectorizer = TfidfVectorizer(max_features=8000, min_df=2, max_df=0.95,
                                 sublinear_tf=True)
    A = vectorizer.fit_transform(X_train)
    B = vectorizer.transform(X_test)
    for name, model in (
            ("Logistic Regression",
             LogisticRegression(C=10, max_iter=2000, random_state=42)),
            ("Linear SVM", LinearSVC(C=1.0, random_state=42,
                                     max_iter=5000))):
        model.fit(A, train["Mood_Encoded"])
        metrics = evaluate_predictions(test["Mood_Encoded"], model.predict(B))
        rows.append({"Features": variant, "Model": name,
                     "Vocabulary": A.shape[1],
                     "Accuracy": metrics["Accuracy"],
                     "F1 (macro)": metrics["F1 (macro)"]})

result = pd.DataFrame(rows)
result.to_csv(OUTPUTS_DIR / "keyword_ablation.csv", index=False)

print("=" * 70)
print("KEYWORD-LEAKAGE CHECK  (chance level = 12.5%)")
print("=" * 70)
print(result.round(4).to_string(index=False))
print("\nSTEP 17 COMPLETED SUCCESSFULLY")
