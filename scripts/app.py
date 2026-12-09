# ============================================================
# Song Mood Classification Project
# STEP 17 - Streamlit application
#
# Run from the scripts folder:   streamlit run app.py
# ============================================================

import html
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer

from common import (
    MODELS_DIR, OUTPUTS_DIR, clean_text, load_model, load_vectorizer,
    labels_for, analyse_prediction
)

st.set_page_config(page_title="Song Mood Classifier", page_icon="🎵",
                   layout="wide")

# Models that can give probabilities (file name per display name)
MODEL_OPTIONS = {
    "Logistic Regression (calibrated)": "logistic_calibrated.pkl",
    "Linear SVM (calibrated)": "svm_calibrated.pkl",
    "Logistic Regression (raw)": "logistic_regression.pkl",
    "Logistic Regression (sigmoid)": "logistic_sigmoid.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Voting Ensemble": "voting_ensemble.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.json",
}
available = {n: f for n, f in MODEL_OPTIONS.items()
             if (MODELS_DIR / f).exists()}


@st.cache_resource
def get_vectorizer():
    return load_vectorizer()


@st.cache_resource
def get_model(file_name):
    return load_model(file_name)


if not available:
    st.error("No trained models found in the models/ folder. "
             "Run the training scripts first.")
    st.stop()

vectorizer = get_vectorizer()

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

st.sidebar.title("Settings")
model_name = st.sidebar.selectbox("Model", list(available))
show_lime = st.sidebar.checkbox("Show LIME explanation", value=True)
lime_samples = st.sidebar.slider("LIME samples", 200, 2000, 500, 100,
                                 help="More samples = slower but steadier.")
st.sidebar.caption(
    "Mood labels were created by keyword rules, so the model learns "
    "those rules. Treat results as a demo, not ground truth.")

try:
    model = get_model(available[model_name])
except Exception as error:
    st.error(f"Could not load **{model_name}**: {error}\n\n"
             "Re-create it by running `15_ensemble_models.py` (or "
             "`run_all.py`), or pick another model in the sidebar.")
    st.stop()
labels = labels_for(model)

# ------------------------------------------------------------
# Main page
# ------------------------------------------------------------

st.title("🎵 Song Mood Classifier")
st.write("Paste song lyrics to predict their mood, see how certain the "
         "model is, and which words drove the decision.")

tab_predict, tab_results = st.tabs(["Predict", "Project results"])

with tab_predict:
    lyrics = st.text_area("Song lyrics", height=220,
                          placeholder="Paste lyrics here...")

    if st.button("Predict mood", type="primary"):
        cleaned = clean_text(lyrics)
        words = cleaned.split()
        known = [w for w in words if w in vectorizer.vocabulary_]

        if not words:
            st.warning("No usable words found. Please paste some lyrics.")
            st.stop()
        if not known:
            st.warning("None of these words are in the model's vocabulary, "
                       "so a prediction would be meaningless.")
            st.stop()

        probs = model.predict_proba(vectorizer.transform([cleaned]))[0]
        best = int(probs.argmax())
        info = analyse_prediction(probs)

        left, right = st.columns([1, 1])

        with left:
            st.subheader(f"Predicted mood: {labels[best]}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Confidence", f"{info['confidence']:.0%}")
            c2.metric("Margin", f"{info['margin']:.0%}",
                      help="Gap between the top two moods")
            c3.metric("Entropy", f"{info['entropy']:.2f}",
                      help="0 = certain, 1 = completely unsure")

            if info["level"] == "Low uncertainty":
                st.success(info["level"])
            elif info["level"] == "Moderate uncertainty":
                st.warning(f"{info['level']}: " + "; ".join(info["reasons"]))
            else:
                st.error(f"{info['level']}: " + "; ".join(info["reasons"]))

            coverage = len(known) / len(words)
            if coverage < 0.5:
                st.info(f"Only {coverage:.0%} of the words are known to the "
                        "model, so the result may be unreliable.")

            if "calibrated" not in model_name.lower() and \
                    model_name in ("Random Forest", "XGBoost",
                                   "Naive Bayes"):
                st.caption("These probabilities are not calibrated and "
                           "tend to be over- or under-confident.")

        with right:
            st.subheader("Mood probabilities")
            prob_df = pd.DataFrame({"Mood": labels, "Probability": probs}
                                   ).set_index("Mood")
            st.bar_chart(prob_df)

        # ---- word contributions for the linear model ----------
        if model_name == "Logistic Regression (raw)":
            st.subheader("Word contributions (coefficient × TF-IDF)")
            vec = vectorizer.transform([cleaned])
            names = vectorizer.get_feature_names_out()
            contrib = model.coef_[best] * vec.toarray()[0]
            idx = np.nonzero(vec.toarray()[0])[0]
            idx = idx[np.argsort(np.abs(contrib[idx]))[::-1][:10]]
            st.dataframe(pd.DataFrame({
                "Word": names[idx], "Contribution": contrib[idx]}),
                hide_index=True)

        # ---- LIME ----------------------------------------------
        if show_lime:
            st.subheader("LIME explanation")
            with st.spinner("Generating LIME explanation..."):
                def predict_fn(texts):
                    return model.predict_proba(
                        vectorizer.transform([clean_text(t) for t in texts]))

                explainer = LimeTextExplainer(class_names=labels,
                                              random_state=42)
                exp = explainer.explain_instance(
                    lyrics, predict_fn, labels=[best],
                    num_features=10, num_samples=lime_samples)

            weights = dict(exp.as_list(label=best))
            mood = labels[best]
            GREEN, RED = "#2e9e5b", "#d64545"

            st.caption(f"Words that push the prediction TOWARDS **{mood}** "
                       f"are green; words that push AGAINST it are red. "
                       f"Longer bar = stronger effect.")

            chart_df = pd.DataFrame({
                "Word": list(weights),
                "Effect": list(weights.values()),
                "Direction": [f"Supports {mood}" if v > 0
                              else f"Opposes {mood}"
                              for v in weights.values()],
            })
            chart = (
                alt.Chart(chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("Effect:Q", title="Effect on predicted mood"),
                    y=alt.Y("Word:N", sort="-x", title=None,
                            axis=alt.Axis(labelOverlap=False, labelLimit=220,
                                          labelFontSize=13)),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=[f"Supports {mood}", f"Opposes {mood}"],
                            range=[GREEN, RED]),
                        legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Word", alt.Tooltip("Effect:Q", format=".4f")],
                )
                .properties(height=max(240, 34 * len(chart_df)))
            )
            try:
                st.altair_chart(chart, width="stretch")
            except TypeError:                      # older Streamlit
                st.altair_chart(chart, use_container_width=True)

            # Lyrics with highlighted words (fixed colours, readable
            # in both light and dark themes)
            biggest = max(abs(v) for v in weights.values()) or 1.0
            pieces = []
            for part in re.split(r"(\w+)", lyrics):
                if part in weights:
                    value = weights[part]
                    alpha = 0.35 + 0.65 * abs(value) / biggest
                    colour = "46,158,91" if value > 0 else "214,69,69"
                    pieces.append(
                        f'<span style="background: rgba({colour},{alpha:.2f});'
                        f'color:#ffffff;padding:1px 4px;border-radius:4px;'
                        f'font-weight:600">{html.escape(part)}</span>')
                else:
                    pieces.append(html.escape(part))

            st.markdown("**Lyrics with highlighted words**")
            st.markdown(
                '<div style="background:#1b1f27;color:#e8eaed;'
                'padding:16px 20px;border-radius:10px;line-height:1.8;'
                'font-size:16px;white-space:pre-wrap;max-height:380px;'
                'overflow-y:auto;border:1px solid #3a4150">'
                + "".join(pieces) + "</div>",
                unsafe_allow_html=True)

with tab_results:
    st.write("Results produced by the training and evaluation scripts.")

    csv_files = [
        ("Final model comparison", "model_comparison_final.csv"),
        ("Calibration results", "calibration_results.csv"),
        ("Ensemble results", "ensemble_results.csv"),
    ]
    for title, file_name in csv_files:
        path = OUTPUTS_DIR / file_name
        if path.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(path).round(4), hide_index=True)

    images = [
        ("Model comparison", "model_comparison_final.png"),
        ("Reliability diagram", "calibration_reliability.png"),
        ("Uncertainty analysis", "uncertainty_analysis.png"),
        ("Global SHAP importance", "shap_global_importance.png"),
    ]
    for title, file_name in images:
        path = OUTPUTS_DIR / file_name
        if path.exists():
            st.subheader(title)
            st.image(str(path))
