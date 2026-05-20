import contextlib
import csv
import io
import logging
import os
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)


try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:
    chromadb = None
    SentenceTransformer = None


class RAGService:
    def __init__(self, knowledge_path=None, db_path=None, master_data_path=None, data_path=None):
        self.knowledge_path = Path(knowledge_path or PROJECT_ROOT / "knowledge_base")
        self.master_data_path = Path(master_data_path or PROJECT_ROOT / "MasterData")
        self.data_path = Path(data_path or PROJECT_ROOT / "Data")
        self.mode = "csv"

        self.descriptions = self._read_key_value_csv(
            self.master_data_path / "symptom_Description.csv"
        )
        self.precautions = self._read_precaution_csv(
            self.master_data_path / "symptom_precaution.csv"
        )
        self.disease_symptoms = self._read_disease_symptoms(
            self.data_path / "Training.csv"
        )

        if chromadb and SentenceTransformer:
            self.mode = "vector"
            self.embedding_model = self._load_embedding_model()
            self.client = chromadb.PersistentClient(
                path=str(db_path or PROJECT_ROOT / "chroma_db")
            )
            self.collection = self.client.get_or_create_collection("medical_knowledge")

    def ensure_loaded(self):
        if self.mode == "csv":
            if not self.disease_symptoms:
                raise RuntimeError("Base local de sintomas nao encontrada.")
            return

        if self.collection.count() > 0:
            return

        md_count = self.load_markdown_documents()
        master_count = self.load_master_data_documents()

        if md_count == 0 and master_count == 0:
            raise RuntimeError("Nenhum documento encontrado para carregar no RAG.")

    def load_markdown_documents(self):
        documents = []
        ids = []
        metadatas = []

        if not self.knowledge_path.exists():
            return 0

        for file_path in self.knowledge_path.glob("*.md"):
            documents.append(file_path.read_text(encoding="utf-8"))
            ids.append(f"knowledge:{file_path.stem}")
            metadatas.append({"source": "knowledge_base", "file": file_path.name})

        self._upsert_documents(documents, ids, metadatas)
        return len(documents)

    def load_master_data_documents(self):
        documents = []
        ids = []
        metadatas = []

        for disease, description in self.descriptions.items():
            documents.append(self._format_document(disease, description))
            ids.append(f"master:{disease}")
            metadatas.append({"source": "master_data", "disease": disease})

        self._upsert_documents(documents, ids, metadatas)
        return len(documents)

    def search(self, query, limit=2):
        self.ensure_loaded()

        if self.mode == "csv":
            return self._search_local_text(query, limit)

        query_embedding = self._encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=limit,
        )

        return results["documents"][0]

    def search_by_symptoms(self, user_text, symptoms, limit=2):
        self.ensure_loaded()

        if self.mode == "csv":
            return self._search_local_symptoms(symptoms, limit)

        symptom_text = ", ".join(symptoms) if symptoms else "nenhum sintoma identificado"
        query = f"Relato do paciente: {user_text}\nSintomas identificados: {symptom_text}"
        return self.search(query, limit=limit)

    def _search_local_symptoms(self, symptoms, limit):
        requested_symptoms = set(symptoms)
        scored_diseases = []

        for disease, disease_symptoms in self.disease_symptoms.items():
            matches = requested_symptoms.intersection(disease_symptoms)
            if not matches:
                continue

            coverage = len(matches) / max(len(requested_symptoms), 1)
            specificity = len(matches) / max(len(disease_symptoms), 1)
            score = coverage + specificity
            scored_diseases.append((score, len(matches), disease))

        scored_diseases.sort(reverse=True)
        return [
            self._format_document(
                disease,
                self.descriptions.get(disease, "Descricao nao encontrada."),
            )
            for _, _, disease in scored_diseases[:limit]
        ]

    def _search_local_text(self, query, limit):
        query_terms = set(query.lower().replace("_", " ").split())
        scored_documents = []

        for disease, description in self.descriptions.items():
            document = self._format_document(disease, description)
            document_terms = set(document.lower().replace("_", " ").split())
            score = len(query_terms.intersection(document_terms))
            if score:
                scored_documents.append((score, document))

        scored_documents.sort(reverse=True)
        return [document for _, document in scored_documents[:limit]]

    def _format_document(self, disease, description):
        disease_precautions = self.precautions.get(disease, [])
        disease_symptoms = sorted(self.disease_symptoms.get(disease, []))
        symptom_text = ", ".join(disease_symptoms) or "Sintomas nao encontrados."
        precaution_text = "\n".join(
            f"- {precaution}" for precaution in disease_precautions if precaution
        )

        return "\n".join(
            [
                f"Possivel condicao: {disease}",
                f"Sintomas associados na base: {symptom_text}",
                f"Descricao: {description}",
                "Cuidados recomendados:",
                precaution_text or "- Consulte um profissional de saude.",
            ]
        )

    def _upsert_documents(self, documents, ids, metadatas=None):
        if not documents:
            return

        embeddings = self._encode(documents).tolist()
        self.collection.upsert(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )

    @staticmethod
    def _quiet_call(function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return function(*args, **kwargs)

    def _load_embedding_model(self):
        try:
            return self._quiet_call(
                SentenceTransformer,
                "all-MiniLM-L6-v2",
                local_files_only=True,
            )
        except TypeError:
            return self._quiet_call(SentenceTransformer, "all-MiniLM-L6-v2")
        except Exception:
            return self._quiet_call(SentenceTransformer, "all-MiniLM-L6-v2")

    def _encode(self, texts):
        return self._quiet_call(self.embedding_model.encode, texts, show_progress_bar=False)

    @staticmethod
    def _read_disease_symptoms(file_path):
        disease_symptoms = defaultdict(set)
        if not file_path.exists():
            return disease_symptoms

        with open(file_path, newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            symptoms = [column for column in reader.fieldnames if column != "prognosis"]

            for row in reader:
                disease = row["prognosis"]
                for symptom in symptoms:
                    if row.get(symptom) == "1":
                        disease_symptoms[disease].add(symptom)

        return dict(disease_symptoms)

    @staticmethod
    def _read_key_value_csv(file_path):
        values = {}
        if not file_path.exists():
            return values

        with open(file_path, newline="", encoding="utf-8") as csv_file:
            for row in csv.reader(csv_file):
                if len(row) >= 2:
                    values[row[0]] = row[1]

        return values

    @staticmethod
    def _read_precaution_csv(file_path):
        values = {}
        if not file_path.exists():
            return values

        with open(file_path, newline="", encoding="utf-8") as csv_file:
            for row in csv.reader(csv_file):
                if len(row) >= 2:
                    values[row[0]] = row[1:]

        return values
