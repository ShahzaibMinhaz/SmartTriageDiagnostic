# model.py

import spacy

# Load spaCy's English NLP model
nlp = spacy.load("en_core_web_sm")

# Define keywords (very simple rules — we'll improve later)
URGENCY_KEYWORDS = {
    "emergent": ["severe", "sudden", "collapse", "acute", "shortness of breath"],
    "urgent": ["urgent", "rule out", "elevated", "needed immediately"],
    "routine": ["routine", "check-up", "follow-up", "chronic"]
}

MODALITY_KEYWORDS = {
    "CT": ["CT", "computed tomography", "scan", "brain scan"],
    "MRI": ["MRI", "magnetic resonance", "vertebral", "disc"],
    "X-ray": ["X-ray", "chest", "bone", "fracture"],
    "Ultrasound": ["ultrasound", "abdomen", "kidney", "stones", "pregnancy"]
}

def extract_entities(text):
    """
    Extract keywords related to symptoms, urgency, and modality.
    """
    doc = nlp(text.lower())

    extracted = {
        "symptoms": [],
        "urgency": "routine",  # default
        "modality": "unspecified"
    }

    # Extract noun chunks as symptoms
    for chunk in doc.noun_chunks:
        extracted["symptoms"].append(chunk.text.strip())

    # Match urgency keywords
    for level, keywords in URGENCY_KEYWORDS.items():
        if any(word in text.lower() for word in keywords):
            extracted["urgency"] = level
            break

    # Match modality
    for modality, keywords in MODALITY_KEYWORDS.items():
        if any(word in text.lower() for word in keywords):
            extracted["modality"] = modality
            break

    return extracted
