from language_utils import detect_language, normalize_text, symptom_label
from response_generator import generate_response
from symptom_extractor import extract_ambiguous_symptoms, extract_symptoms


YES_ANSWERS = {"s", "sim", "y", "yes"}
NO_ANSWERS = {"n", "nao", "no"}


RELATED_SYMPTOM_QUESTIONS = {
    "pt": {
        "headache": [
            ("high_fever", "Esta sentindo febre alta?"),
            ("nausea", "Esta sentindo enjoo ou nausea?"),
            ("dizziness", "Esta sentindo tontura?"),
            ("throat_irritation", "Esta com dor ou irritacao na garganta?"),
        ],
        "cough": [
            ("high_fever", "Esta sentindo febre alta?"),
            ("breathlessness", "Esta com falta de ar?"),
            ("throat_irritation", "Esta com dor ou irritacao na garganta?"),
            ("chest_pain", "Esta sentindo dor no peito?"),
        ],
        "high_fever": [
            ("headache", "Esta sentindo dor de cabeca?"),
            ("cough", "Esta tossindo?"),
            ("muscle_pain", "Esta com dor no corpo?"),
            ("chills", "Esta sentindo calafrios?"),
        ],
        "mild_fever": [
            ("headache", "Esta sentindo dor de cabeca?"),
            ("cough", "Esta tossindo?"),
            ("muscle_pain", "Esta com dor no corpo?"),
            ("chills", "Esta sentindo calafrios?"),
        ],
        "throat_irritation": [
            ("cough", "Esta tossindo?"),
            ("high_fever", "Esta sentindo febre alta?"),
            ("runny_nose", "Esta com coriza ou nariz escorrendo?"),
            ("congestion", "Esta com nariz entupido?"),
        ],
        "breathlessness": [
            ("cough", "Esta tossindo?"),
            ("chest_pain", "Esta sentindo dor no peito?"),
            ("high_fever", "Esta sentindo febre alta?"),
        ],
        "abdominal_pain": [
            ("nausea", "Esta sentindo enjoo ou nausea?"),
            ("vomiting", "Teve vomito?"),
            ("diarrhoea", "Esta com diarreia?"),
            ("constipation", "Esta com prisao de ventre?"),
        ],
        "stomach_pain": [
            ("nausea", "Esta sentindo enjoo ou nausea?"),
            ("vomiting", "Teve vomito?"),
            ("acidity", "Esta sentindo azia ou queimacao?"),
        ],
    },
    "en": {
        "headache": [
            ("high_fever", "Are you having a high fever?"),
            ("nausea", "Are you feeling nausea?"),
            ("dizziness", "Are you feeling dizzy?"),
            ("throat_irritation", "Do you have throat pain or irritation?"),
        ],
        "cough": [
            ("high_fever", "Are you having a high fever?"),
            ("breathlessness", "Are you short of breath?"),
            ("throat_irritation", "Do you have throat pain or irritation?"),
            ("chest_pain", "Are you having chest pain?"),
        ],
        "high_fever": [
            ("headache", "Do you have a headache?"),
            ("cough", "Are you coughing?"),
            ("muscle_pain", "Do you have body pain?"),
            ("chills", "Are you having chills?"),
        ],
        "mild_fever": [
            ("headache", "Do you have a headache?"),
            ("cough", "Are you coughing?"),
            ("muscle_pain", "Do you have body pain?"),
            ("chills", "Are you having chills?"),
        ],
        "throat_irritation": [
            ("cough", "Are you coughing?"),
            ("high_fever", "Are you having a high fever?"),
            ("runny_nose", "Do you have a runny nose?"),
            ("congestion", "Do you have nasal congestion?"),
        ],
        "breathlessness": [
            ("cough", "Are you coughing?"),
            ("chest_pain", "Are you having chest pain?"),
            ("high_fever", "Are you having a high fever?"),
        ],
        "abdominal_pain": [
            ("nausea", "Are you feeling nausea?"),
            ("vomiting", "Have you vomited?"),
            ("diarrhoea", "Do you have diarrhea?"),
            ("constipation", "Are you constipated?"),
        ],
        "stomach_pain": [
            ("nausea", "Are you feeling nausea?"),
            ("vomiting", "Have you vomited?"),
            ("acidity", "Are you feeling acidity or heartburn?"),
        ],
    },
}


MESSAGES = {
    "pt": {
        "title": "Chatbot medico",
        "instructions": "Descreva seus sintomas em linguagem natural ou digite sair.",
        "prompt": "Voce",
        "yes_no_suffix": "sim/nao",
        "invalid_yes_no": "Responda com sim ou nao.",
        "knowledge_unavailable": "Base de conhecimento indisponivel neste momento:",
        "fever_question": "Voce mencionou febre. Ela e alta?",
        "more_symptoms": "Esta sentindo algo mais? Descreva ou pressione Enter para continuar: ",
        "updated_symptoms": "Sintomas atualizados:",
        "no_new_symptoms": "Nao consegui identificar novos sintomas nessa resposta.",
        "no_symptoms": "Nao consegui identificar sintomas. Tente descrever de outra forma.",
        "identified_symptoms": "Sintomas identificados:",
        "fallback_advice": "Com base nos sintomas identificados, procure orientacao medica se os sintomas persistirem, piorarem ou forem intensos.",
        "response_title": "Resposta:",
    },
    "en": {
        "title": "Medical chatbot",
        "instructions": "Describe your symptoms in natural language or type exit.",
        "prompt": "You",
        "yes_no_suffix": "yes/no",
        "invalid_yes_no": "Answer yes or no.",
        "knowledge_unavailable": "Knowledge base unavailable right now:",
        "fever_question": "You mentioned fever. Is it high?",
        "more_symptoms": "Are you feeling anything else? Describe it or press Enter to continue: ",
        "updated_symptoms": "Updated symptoms:",
        "no_new_symptoms": "I could not identify new symptoms in that answer.",
        "no_symptoms": "I could not identify symptoms. Try describing them another way.",
        "identified_symptoms": "Identified symptoms:",
        "fallback_advice": "Based on the identified symptoms, seek medical guidance if they persist, worsen, or feel severe.",
        "response_title": "Response:",
    },
}


def create_rag_service():
    try:
        from rag_service import RAGService

        rag_service = RAGService()
        rag_service.ensure_loaded()
        return rag_service
    except Exception as error:
        print(f"{MESSAGES['pt']['knowledge_unavailable']} {error}")
        return None


def ask_yes_no(question, language):
    while True:
        suffix = MESSAGES[language]["yes_no_suffix"]
        answer = normalize_text(input(f"{question} ({suffix}): ").strip())

        if answer in YES_ANSWERS:
            return True

        if answer in NO_ANSWERS or answer == "":
            return False

        print(MESSAGES[language]["invalid_yes_no"])


def merge_symptoms(current_symptoms, new_symptoms):
    for symptom in new_symptoms:
        if symptom not in current_symptoms:
            current_symptoms.append(symptom)


def resolve_ambiguous_symptoms(user_text, symptoms, language):
    ambiguous_symptoms = extract_ambiguous_symptoms(user_text)

    if "fever" not in ambiguous_symptoms:
        return

    if "high_fever" in symptoms or "mild_fever" in symptoms:
        return

    if ask_yes_no(MESSAGES[language]["fever_question"], language):
        symptoms.append("high_fever")
    else:
        symptoms.append("mild_fever")


def ask_related_symptoms(symptoms, language):
    asked = set()

    for symptom in list(symptoms):
        for related_symptom, question in RELATED_SYMPTOM_QUESTIONS[language].get(symptom, []):
            if related_symptom in symptoms or related_symptom in asked:
                continue

            asked.add(related_symptom)
            if ask_yes_no(question, language):
                symptoms.append(related_symptom)


def ask_for_more_symptoms(symptoms, language):
    while True:
        extra_text = input(MESSAGES[language]["more_symptoms"]).strip()

        if not extra_text or normalize_text(extra_text) in NO_ANSWERS:
            return

        extra_symptoms = extract_symptoms(extra_text)
        resolve_ambiguous_symptoms(extra_text, extra_symptoms, language)

        if extra_symptoms:
            merge_symptoms(symptoms, extra_symptoms)
            print(MESSAGES[language]["updated_symptoms"])
            print(", ".join(symptom_label(symptom, language) for symptom in symptoms))
            continue

        print(MESSAGES[language]["no_new_symptoms"])


def collect_symptoms(user_text, language):
    symptoms = extract_symptoms(user_text)
    resolve_ambiguous_symptoms(user_text, symptoms, language)

    if not symptoms:
        return []

    ask_related_symptoms(symptoms, language)
    ask_for_more_symptoms(symptoms, language)
    return symptoms


def main():
    print(MESSAGES["pt"]["title"])
    print(MESSAGES["pt"]["instructions"])

    rag_service = create_rag_service()
    current_language = "pt"

    while True:
        user_text = input(f"\n{MESSAGES[current_language]['prompt']}: ").strip()

        if user_text.lower() in {"sair", "exit"}:
            break

        language = detect_language(user_text)
        current_language = language
        symptoms = collect_symptoms(user_text, language)

        if not symptoms:
            print(MESSAGES[language]["no_symptoms"])
            continue

        readable_symptoms = [symptom_label(symptom, language) for symptom in symptoms]
        print(MESSAGES[language]["identified_symptoms"])
        print(", ".join(readable_symptoms))

        if not rag_service:
            print(f"\n{MESSAGES[language]['fallback_advice']}")
            continue

        retrieved_documents = rag_service.search_by_symptoms(user_text, symptoms)
        print(f"\n{MESSAGES[language]['response_title']}")
        print(generate_response(symptoms, retrieved_documents, language))


if __name__ == "__main__":
    main()
