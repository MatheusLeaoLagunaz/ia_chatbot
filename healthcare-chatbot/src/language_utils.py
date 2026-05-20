import re
import unicodedata


PORTUGUESE_MARKERS = {
    "estou",
    "sinto",
    "sentindo",
    "dor",
    "cabeca",
    "cabeça",
    "febre",
    "enjoo",
    "nausea",
    "náusea",
    "tontura",
    "garganta",
    "tosse",
    "cansaco",
    "cansaço",
    "corpo",
    "barriga",
    "peito",
    "nariz",
    "falta",
    "ar",
}

ENGLISH_MARKERS = {
    "i",
    "feel",
    "feeling",
    "have",
    "pain",
    "headache",
    "fever",
    "nausea",
    "dizzy",
    "dizziness",
    "cough",
    "throat",
    "fatigue",
    "body",
    "chest",
    "stomach",
    "shortness",
    "breath",
}


SYMPTOM_LABELS = {
    "pt": {
        "abdominal_pain": "dor abdominal",
        "acidity": "azia",
        "back_pain": "dor nas costas",
        "breathlessness": "falta de ar",
        "chest_pain": "dor no peito",
        "chills": "calafrios",
        "congestion": "nariz entupido",
        "constipation": "prisao de ventre",
        "continuous_sneezing": "espirros constantes",
        "cough": "tosse",
        "diarrhoea": "diarreia",
        "dizziness": "tontura",
        "fatigue": "cansaco",
        "headache": "dor de cabeca",
        "high_fever": "febre alta",
        "itching": "coceira",
        "joint_pain": "dor nas articulacoes",
        "loss_of_appetite": "falta de apetite",
        "mild_fever": "febre baixa",
        "muscle_pain": "dor no corpo",
        "nausea": "enjoo ou nausea",
        "runny_nose": "coriza",
        "skin_rash": "manchas na pele",
        "stomach_pain": "dor no estomago",
        "throat_irritation": "irritacao na garganta",
        "vomiting": "vomito",
    },
    "en": {
        "abdominal_pain": "abdominal pain",
        "acidity": "acidity",
        "back_pain": "back pain",
        "breathlessness": "shortness of breath",
        "chest_pain": "chest pain",
        "chills": "chills",
        "congestion": "congestion",
        "constipation": "constipation",
        "continuous_sneezing": "continuous sneezing",
        "cough": "cough",
        "diarrhoea": "diarrhea",
        "dizziness": "dizziness",
        "fatigue": "fatigue",
        "headache": "headache",
        "high_fever": "high fever",
        "itching": "itching",
        "joint_pain": "joint pain",
        "loss_of_appetite": "loss of appetite",
        "mild_fever": "mild fever",
        "muscle_pain": "body pain",
        "nausea": "nausea",
        "runny_nose": "runny nose",
        "skin_rash": "skin rash",
        "stomach_pain": "stomach pain",
        "throat_irritation": "throat irritation",
        "vomiting": "vomiting",
    },
}


CONDITION_LABELS = {
    "pt": {
        "Typhoid": "febre tifoide",
        "Malaria": "malaria",
        "Dengue": "dengue",
        "Common Cold": "resfriado comum",
        "Flu": "gripe",
        "Allergy": "alergia",
        "Migraine": "enxaqueca",
        "Pneumonia": "pneumonia",
        "Bronchial Asthma": "asma bronquica",
    },
    "en": {},
}


def detect_language(text):
    normalized = normalize_text(text)
    words = set(normalized.split())
    pt_score = len(words.intersection(normalize_text(" ".join(PORTUGUESE_MARKERS)).split()))
    en_score = len(words.intersection(ENGLISH_MARKERS))

    if pt_score > en_score:
        return "pt"

    if en_score > pt_score:
        return "en"

    return "pt"


def normalize_text(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def symptom_label(symptom, language):
    return SYMPTOM_LABELS.get(language, {}).get(symptom, symptom.replace("_", " "))


def condition_label(condition, language):
    return CONDITION_LABELS.get(language, {}).get(condition, condition)
