# ============================================================
# Song Mood Classification Project
# STEP 6 - Train Logistic Regression (main) + Naive Bayes
# ============================================================

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from common import MODELS_DIR, load_tfidf_data, labels_for

X_train, X_test, y_train, y_test = load_tfidf_data()
print("Training TF-IDF:", X_train.shape, " Testing TF-IDF:", X_test.shape)

print("\n" + "=" * 60)
print("TRAINING LOGISTIC REGRESSION")
print("=" * 60)

logistic_model = LogisticRegression(C=10, max_iter=2000, random_state=42)
logistic_model.fit(X_train, y_train)
joblib.dump(logistic_model, MODELS_DIR / "logistic_regression.pkl")
print("Saved. Classes:", labels_for(logistic_model))

print("\n" + "=" * 60)
print("TRAINING MULTINOMIAL NAIVE BAYES")
print("=" * 60)

# alpha=0.1 chosen by cross-validation (default 1.0 is too strong here)
naive_bayes_model = MultinomialNB(alpha=0.1)
naive_bayes_model.fit(X_train, y_train)
joblib.dump(naive_bayes_model, MODELS_DIR / "naive_bayes.pkl")
print("Saved. Classes:", labels_for(naive_bayes_model))

print("\nSTEP 6 COMPLETED SUCCESSFULLY")
