import streamlit as st
import pandas as pd
from deep_translator import GoogleTranslator
import joblib

# Load mock referrals CSV
sample_df = pd.read_csv("data/triage_data.csv")

# Load model
model = joblib.load("model/urgency_model.pkl")

# Translation function
def translate_to_english(text: str) -> str:
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        return translated
    except Exception as e:
        return text

st.title("🧠 AI-Powered Triage Assistant for Diagnostic Imaging")

# Select sample referral or paste your own text
selected_referral = st.selectbox("Choose a sample referral", sample_df['referral_text'])
input_text = st.text_area("Or paste referral text here")

# Use input_text if available, otherwise selected referral
if input_text.strip() != "":
    referral_text = input_text
else:
    referral_text = selected_referral

# Translate referral text to English
translated_text = translate_to_english(referral_text)

# Show original and translated text
st.markdown("**Original Text:**")
st.write(referral_text)

st.markdown("**Translated Text (to English):**")
st.write(translated_text)

# Predict urgency
prediction = model.predict([translated_text])
st.markdown(f"**Urgency Prediction:** {prediction[0]}")
