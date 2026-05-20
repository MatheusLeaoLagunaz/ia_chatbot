import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_PATH = PROJECT_ROOT / "Data" / "Training.csv"


# Canonical symptom names must match the columns in Data/Training.csv.
SYMPTOM_ALIASES = {
    "itching": ["coceira", "comichao", "pele cocando", "itchy skin"],
    "skin_rash": ["manchas na pele", "erupcao na pele", "irritacao na pele", "rash"],
    "continuous_sneezing": [
        "espirrando muito",
        "espirros constantes",
        "espirro sem parar",
        "sneezing a lot",
        "continuous sneezing",
    ],
    "shivering": ["tremedeira", "calafrios", "estou tremendo", "shivering"],
    "chills": ["calafrio", "arrepios", "frio no corpo", "chills"],
    "joint_pain": [
        "dor nas juntas",
        "dor nas articulacoes",
        "articulacoes doloridas",
        "joint pain",
    ],
    "stomach_pain": ["dor no estomago", "estomago doendo", "stomach pain"],
    "acidity": ["azia", "queimacao", "refluxo", "heartburn", "acid reflux"],
    "vomiting": ["vomito", "vomitando", "vomitei", "vontade de vomitar", "vomiting"],
    "fatigue": ["cansaco", "fraqueza", "moleza", "exaustao", "fatigue", "tired"],
    "cough": ["tosse", "tossindo", "cough", "coughing"],
    "high_fever": ["febre alta", "temperatura alta", "febril", "high fever"],
    "mild_fever": ["febre baixa", "febre leve", "mild fever", "low fever"],
    "headache": ["dor de cabeca", "cabeca doendo", "enxaqueca", "headache"],
    "nausea": ["nausea", "enjoo", "enjoado", "mal estar", "feeling sick"],
    "breathlessness": [
        "falta de ar",
        "dificuldade para respirar",
        "sem ar",
        "shortness of breath",
        "trouble breathing",
    ],
    "throat_irritation": [
        "dor de garganta",
        "garganta inflamada",
        "garganta esta inflamada",
        "irritacao na garganta",
        "garganta irritada",
        "sore throat",
        "throat irritation",
    ],
    "muscle_pain": [
        "dor no corpo",
        "dores no corpo",
        "corpo dolorido",
        "dor muscular",
        "musculos doloridos",
        "body pain",
        "body aches",
        "muscle pain",
    ],
    "chest_pain": ["dor no peito", "peito doendo", "chest pain"],
    "abdominal_pain": ["dor abdominal", "dor na barriga", "barriga doendo", "abdominal pain"],
    "diarrhoea": ["diarreia", "intestino solto", "diarrhea", "diarrhoea"],
    "constipation": ["prisao de ventre", "constipacao", "intestino preso", "constipation"],
    "dizziness": ["tontura", "tonto", "vertigem", "dizziness", "dizzy"],
    "loss_of_appetite": ["falta de apetite", "sem apetite", "loss of appetite"],
    "runny_nose": ["nariz escorrendo", "coriza", "runny nose"],
    "congestion": ["nariz entupido", "congestao nasal", "nasal congestion"],
    "neck_pain": ["dor no pescoco", "pescoco doendo", "neck pain"],
    "back_pain": ["dor nas costas", "costas doendo", "back pain"],
}


AMBIGUOUS_SYMPTOM_ALIASES = {
    "fever": ["febre", "fever"],
}


def normalize_text(text):
    """Normalize user text and dataset labels to the same searchable format."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def load_symptom_catalog(training_path=DEFAULT_TRAINING_PATH):
    with open(training_path, newline="", encoding="utf-8") as csv_file:
        header = next(csv.reader(csv_file))

    return [column.strip() for column in header if column.strip() != "prognosis"]


@lru_cache(maxsize=1)
def build_alias_index():
    symptoms = set(load_symptom_catalog())
    aliases = {}

    for symptom in symptoms:
        aliases.setdefault(symptom, set()).add(normalize_text(symptom))

    for symptom, symptom_aliases in SYMPTOM_ALIASES.items():
        if symptom not in symptoms:
            continue

        for alias in symptom_aliases:
            aliases.setdefault(symptom, set()).add(normalize_text(alias))

    return {
        symptom: sorted(values, key=len, reverse=True)
        for symptom, values in aliases.items()
    }


def extract_symptoms(text):
    normalized_input = f" {normalize_text(text)} "
    symptom_matches = []

    for symptom, aliases in build_alias_index().items():
        for alias in aliases:
            if not alias:
                continue

            position = normalized_input.find(f" {alias} ")
            if position != -1:
                symptom_matches.append((position, symptom))
                break

    return [
        symptom
        for _, symptom in sorted(symptom_matches, key=lambda match: match[0])
    ]


def extract_ambiguous_symptoms(text):
    normalized_input = f" {normalize_text(text)} "
    mentions = []

    for symptom, aliases in AMBIGUOUS_SYMPTOM_ALIASES.items():
        for alias in aliases:
            if f" {normalize_text(alias)} " in normalized_input:
                mentions.append(symptom)
                break

    return mentions


def format_symptom(symptom):
    return symptom.replace("_", " ")
