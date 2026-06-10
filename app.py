import streamlit as st
import pandas as pd
import joblib
from deep_translator import GoogleTranslator
from datetime import datetime, timedelta
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
import random
import base64

# Load model and vectorizer
model = joblib.load("model/urgency_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Translate to English
def translate_to_english(text: str) -> str:
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        return text

# Custom alert function with Siemens colors
def siemens_alert(msg, alert_type="success"):
    colors = {
        "success": {
            "bg": "#009CA6",       # Siemens blue
            "border": "#007B85",
            "text": "white"
        },
        "error_urgent": {
            "bg": "#B00020",       # strong red
            "border": "#7A0015",
            "text": "white"
        },
        "error_emergent": {
            "bg": "#F36F21",       # Siemens orange
            "border": "#BF5510",
            "text": "white"
        },
        "error": {
            "bg": "#D32F2F",       # generic error red
            "border": "#9A0007",
            "text": "white"
        }
    }
    c = colors.get(alert_type, colors["success"])
    st.markdown(f"""
        <div style="
            background-color: {c['bg']};
            border-left: 5px solid {c['border']};
            padding: 1rem;
            border-radius: 0.45rem;
            color: {c['text']};
            font-weight: 600;
            ">
            {msg}
        </div>
        """, unsafe_allow_html=True)

# Siemens Healthineers theme override
custom_css = """
<style>

/* Sidebar - Siemens Blue */
[data-testid="stSidebar"] {
    background-color: #009CA6 !important;
    color: white;
}
[data-testid="stSidebar"] .css-1v0mbdj, .css-1v0mbdj {
    color: white !important;
}

/* Headings and metrics */
h1, h2, h3, h4, .stMetricValue {
    color: #009CA6;
    font-weight: bold;
}

/* Text inside the dropzone */
[data-testid="stFileUploaderDropzone"] span, 
[data-testid="stFileUploaderDropzone"] div, 
[data-testid="stFileUploaderDropzone"] label {
    color: #009CA6 !important;
    opacity: 1 !important; /* ensure text fully visible */
}

/* Style the uploader caption text */
[data-testid="stFileUploaderCaption"] {
    color: #009CA6 !important;  /* Siemens blue */
    font-weight: 600;
    opacity: 1 !important;      /* ensure fully visible */
}

</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Language dictionaries
LANG_STRINGS = {
    "English": {
        "app_title": '<h1><span style="color:#F36F21; font-weight:bold;">SenseAI</span>: Smart Triage for Diagnostic Pathways</h1>',
        "sidebar_language": "Select Language",
        "page_select": "Choose page",
        "pages": ["Triage Assistant", "Analytics Dashboard"],
        "header_upload": "Upload CSV or Manually Type the Referral",
        "upload_label": "Upload CSV file (with 'referral_text' and optional 'urgency' columns)",
        "textarea_placeholder": "Enter referral text here...",
        "analyze_button": "Analyze Referral",
        "empty_text_error": "Please enter referral text.",
        "translated_text": "**Translated Text (to English):**",
        "uploaded_success": "Uploaded {n} referrals processed and added.",
        "referral_saved": "Referral saved to session history.",
        "referral_history": "Referral History (session)",
        "no_referrals": "No referrals analyzed yet.",
        "analytics_header": "📊 Analytics Dashboard",
        "total_referrals": "Total Referrals Analyzed",
        "no_data_trends": "No data available to plot referral trends over time.",
        "top_words": "Top Words in Referral Texts by Urgency",
        "developed_tag": "Developed for Siemens Graduate Program 2025"
    },
    "German": {
        "app_title": '<h1><span style="color:#F36F21; font-weight:bold;">SenseAI</span>: Intelligente Triage für diagnostische Wege</h1>',
        "sidebar_language": "Sprache auswählen",
        "page_select": "Seite auswählen",
        "pages": ["Triage-Assistent", "Analytisches Dashboard"],
        "header_upload": "CSV hochladen oder Überweisung manuell eingeben",
        "upload_label": "CSV-Datei hochladen (mit 'referral_text' und optional 'urgency'-Spalten)",
        "textarea_placeholder": "Überweisungstext hier eingeben...",
        "analyze_button": "Überweisung analysieren",
        "empty_text_error": "Bitte geben Sie den Überweisungstext ein.",
        "translated_text": "**Übersetzter Text (auf Englisch):**",
        "uploaded_success": "{n} hochgeladene Überweisungen verarbeitet und hinzugefügt.",
        "referral_saved": "Überweisung im Sitzungsverlauf gespeichert.",
        "referral_history": "Überweisungsverlauf (Sitzung)",
        "no_referrals": "Noch keine Überweisungen analysiert.",
        "analytics_header": "📊 Analytisches Dashboard",
        "total_referrals": "Insgesamt analysierte Überweisungen",
        "no_data_trends": "Keine Daten zum Plotten der Überweisungsverläufe verfügbar.",
        "top_words": "Häufigste Wörter in Überweisungen nach Dringlichkeit",
        "developed_tag": "Entwickelt für das Siemens Graduate Program 2025"
    }
}

# Sidebar language selector
language = st.sidebar.selectbox(
    LANG_STRINGS["English"]["sidebar_language"],
    options=["English", "German"],
    index=0
)
L = LANG_STRINGS[language]

# Session state for referrals
if "referrals_data" not in st.session_state:
    st.session_state.referrals_data = pd.DataFrame(
        columns=["referral_text", "translated_text", "predicted_urgency", "timestamp"]
    )

# App title
st.markdown(L["app_title"], unsafe_allow_html=True)

# Navigation
page = st.sidebar.selectbox(L["page_select"], L["pages"])

if page == L["pages"][0]:  # Triage Assistant / Triage-Assistent
    st.header(L["header_upload"])

    uploaded_file = st.file_uploader(L["upload_label"], type=["csv"])
    if uploaded_file is not None:
        df_uploaded = pd.read_csv(uploaded_file)

        for _, row in df_uploaded.iterrows():
            text = row["referral_text"]
            translated = translate_to_english(text)
            urgency = row.get("urgency", None)

            if not urgency or pd.isna(urgency):
                X = vectorizer.transform([translated])
                urgency = model.predict(X)[0]

            simulated_timestamp = datetime.now() - timedelta(days=random.randint(0, 10))

            new_entry = {
                "referral_text": text,
                "translated_text": translated,
                "predicted_urgency": urgency,
                "timestamp": simulated_timestamp
            }
            st.session_state.referrals_data = pd.concat(
                [st.session_state.referrals_data, pd.DataFrame([new_entry])],
                ignore_index=True
            )
        siemens_alert(L["uploaded_success"].format(n=len(df_uploaded)), alert_type="success")

    input_text = st.text_area("", placeholder=L["textarea_placeholder"])
    if st.button(L["analyze_button"]):
        if not input_text.strip():
            siemens_alert(L["empty_text_error"], alert_type="error")
        else:
            translated_text = translate_to_english(input_text)
            st.write(L["translated_text"])
            st.write(translated_text)

            X = vectorizer.transform([translated_text])
            prediction = model.predict(X)[0]

            if prediction.lower() == "urgent":
                siemens_alert(f"🚨 {L['analyze_button'].split()[0]}: {prediction} 🚨", alert_type="error_urgent")
            elif prediction.lower() == "emergent":
                siemens_alert(f"🔥 {L['analyze_button'].split()[0]}: {prediction} 🔥", alert_type="error_emergent")
            else:
                siemens_alert(f"{L['analyze_button'].split()[0]}: {prediction}", alert_type="success")

            simulated_timestamp = datetime.now() - timedelta(days=random.randint(0, 10))

            new_entry = {
                "referral_text": input_text,
                "translated_text": translated_text,
                "predicted_urgency": prediction,
                "timestamp": simulated_timestamp
            }
            st.session_state.referrals_data = pd.concat(
                [st.session_state.referrals_data, pd.DataFrame([new_entry])],
                ignore_index=True
            )
            st.write(L["referral_saved"])

    if not st.session_state.referrals_data.empty:
        st.markdown(f"### {L['referral_history']}")
        st.dataframe(st.session_state.referrals_data)

elif page == L["pages"][1]:  # Analytics Dashboard / Analytisches Dashboard
    st.header(L["analytics_header"])
    df = st.session_state.referrals_data

    if df.empty:
        st.info(L["no_referrals"])
    else:
        st.metric(L["total_referrals"], len(df))

        fig1 = px.pie(df, names="predicted_urgency", title="% Referrals by Urgency",
                      color_discrete_sequence=["#009CA6", "#F36F21", "#AAAAAA"])
        st.plotly_chart(fig1)

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
        df["date"] = df["timestamp"].dt.date
        trend_data = df.groupby(["date", "predicted_urgency"]).size().reset_index(name="count")

        if trend_data.empty:
            st.warning(L["no_data_trends"])
        else:
            fig2 = px.line(trend_data, x="date", y="count", color="predicted_urgency", title="Referral Trends Over Time",
                           color_discrete_sequence=["#009CA6", "#F36F21", "#AAAAAA"])
            st.plotly_chart(fig2)

        st.subheader(L["top_words"])
        top_n = 10
        vectorizer_cv = CountVectorizer(stop_words='english')

        urgencies = df['predicted_urgency'].unique()
        for urgency in urgencies:
            subset = df[df['predicted_urgency'] == urgency]
            if subset.empty:
                continue

            X = vectorizer_cv.fit_transform(subset['translated_text'])
            sum_words = X.sum(axis=0)
            words_freq = [(word, sum_words[0, idx]) for word, idx in vectorizer_cv.vocabulary_.items()]
            words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)[:top_n]

            if not words_freq:
                continue

            words, freqs = zip(*words_freq)

            fig = px.bar(x=freqs, y=words, orientation='h',
                         title=f"Top {top_n} Words for Urgency: {urgency}",
                         color_discrete_sequence=["#009CA6"])
            st.plotly_chart(fig)

# Footer logo (bottom-right)
logo_base64 = base64.b64encode(open("assets/logo.png", "rb").read()).decode()
st.markdown(
    f"""
    <div style="position: fixed; bottom: 20px; right: 30px; text-align: right; opacity: 0.9; font-size: 12px;">
        <img src="data:image/png;base64,{logo_base64}" width="120"><br>
        <span style="color:#F36F21;">{L['developed_tag']}</span>
    </div>
    """,
    unsafe_allow_html=True
)
