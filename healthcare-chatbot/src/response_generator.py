from language_utils import condition_label, symptom_label


EMERGENCY_SIGNS = {
    "pt": [
        "falta de ar intensa",
        "dor no peito",
        "confusao mental",
        "desmaio",
        "febre persistente ou muito alta",
        "desidratacao",
        "piora rapida dos sintomas",
    ],
    "en": [
        "severe shortness of breath",
        "chest pain",
        "confusion",
        "fainting",
        "persistent or very high fever",
        "dehydration",
        "rapid worsening of symptoms",
    ],
}


MESSAGES = {
    "pt": {
        "not_found": (
            "Nao encontrei informacoes suficientes na base para relacionar esses "
            "sintomas. Se eles persistirem, piorarem ou forem intensos, procure "
            "orientacao medica."
        ),
        "intro": "Com base nos sintomas informados, encontrei condicoes que podem estar relacionadas.",
        "symptoms": "Sintomas considerados:",
        "conditions": "Possibilidades encontradas na base:",
        "no_diagnosis": (
            "Isso nao fecha um diagnostico. A resposta serve como triagem inicial "
            "e deve ser confirmada por um profissional de saude."
        ),
        "urgent": "Procure atendimento com urgencia se houver:",
        "guidance": (
            "Enquanto acompanha os sintomas, mantenha hidratacao, evite "
            "automedicacao e procure avaliacao se houver persistencia ou piora."
        ),
    },
    "en": {
        "not_found": (
            "I did not find enough information in the knowledge base to relate "
            "these symptoms. If they persist, worsen, or feel severe, seek "
            "medical guidance."
        ),
        "intro": "Based on the symptoms provided, I found conditions that may be related.",
        "symptoms": "Symptoms considered:",
        "conditions": "Possibilities found in the knowledge base:",
        "no_diagnosis": (
            "This is not a diagnosis. Treat it as initial triage and confirm it "
            "with a healthcare professional."
        ),
        "urgent": "Seek urgent care if you have:",
        "guidance": (
            "While monitoring symptoms, stay hydrated, avoid self-medication, "
            "and seek evaluation if symptoms persist or worsen."
        ),
    },
}


def generate_response(symptoms, retrieved_documents, language="pt"):
    if not retrieved_documents:
        return MESSAGES[language]["not_found"]

    symptom_text = ", ".join(symptom_label(symptom, language) for symptom in symptoms)
    conditions = [_extract_condition(document) for document in retrieved_documents]
    conditions = [condition_label(condition, language) for condition in conditions if condition]

    response_parts = [
        MESSAGES[language]["intro"],
        f"{MESSAGES[language]['symptoms']} {symptom_text}.",
    ]

    if conditions:
        response_parts.append(
            f"{MESSAGES[language]['conditions']} {', '.join(conditions)}."
        )

    response_parts.extend(
        [
            MESSAGES[language]["no_diagnosis"],
            MESSAGES[language]["guidance"],
            f"{MESSAGES[language]['urgent']} {', '.join(EMERGENCY_SIGNS[language])}.",
        ]
    )

    return "\n\n".join(response_parts)


def _extract_condition(document):
    for line in document.splitlines():
        if line.startswith("Possivel condicao:"):
            return line.split(":", 1)[1].strip()
        if line.startswith("Doenca:"):
            return line.split(":", 1)[1].strip()

    return ""
