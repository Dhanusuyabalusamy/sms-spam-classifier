"""Streamlit web app for the SMS Spam Classifier.

Run:  streamlit run app.py
"""
from pathlib import Path

import joblib
import streamlit as st

from train import clean_text

MODEL_DIR = Path(__file__).parent / "models"

EXAMPLES = {
    "🎁 Prize scam": "Congratulations! You won a free prize, click here now",
    "🏦 Bank alert": "URGENT! Your account has been suspended. Verify your details at http://bit.ly/secure-login",
    "💸 Loan offer": "Get a loan approved in 5 minutes with no documents. Apply now!",
    "🎓 College": "Hey, are we meeting at college tomorrow?",
    "📚 Study": "Can you send me the notes for the Java lab?",
    "🍽️ Lunch": "Let's have lunch in the canteen at 1 pm",
}

st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "spam_model.joblib")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    return model, vectorizer


def set_example(text):
    st.session_state["message"] = text


st.markdown(
    "<h1 style='text-align:center;'>📩 SMS Spam Classifier</h1>"
    "<p style='text-align:center;color:gray;'>Paste any SMS or email message and find out "
    "whether it is <b>Spam</b> or <b>Ham (Not Spam)</b>.</p>",
    unsafe_allow_html=True,
)

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error("Model not found. Please run `python train.py` first to train and save the model.")
    st.stop()

st.subheader("Try an example")
cols = st.columns(3)
for i, (label, text) in enumerate(EXAMPLES.items()):
    cols[i % 3].button(label, key=f"ex_{i}", on_click=set_example, args=(text,), use_container_width=True)

st.text_area("Enter your message", key="message", height=140, placeholder="Type or paste a message here...")

if st.button("🔍 Predict", type="primary", use_container_width=True):
    message = st.session_state.get("message", "").strip()
    if not message:
        st.warning("Please enter a message first.")
    else:
        vec = vectorizer.transform([clean_text(message)])
        proba = model.predict_proba(vec)[0]  # [P(ham), P(spam)]
        is_spam = proba[1] >= 0.5
        confidence = proba[1] if is_spam else proba[0]

        if is_spam:
            st.error("🚨 **SPAM** — this message looks suspicious.")
        else:
            st.success("✅ **HAM (Not Spam)** — this message looks safe.")
        st.metric("Confidence", f"{confidence * 100:.2f}%")
        st.progress(float(confidence))
        st.caption(f"Spam probability: {proba[1] * 100:.2f}%  |  Ham probability: {proba[0] * 100:.2f}%")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.9em;'>"
    "Developed by <b>DHANUSUYA B</b> | Roll No: 25ITR022 | Department of Information Technology"
    "</div>",
    unsafe_allow_html=True,
)
