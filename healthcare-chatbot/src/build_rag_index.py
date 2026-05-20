from rag_service import RAGService


def main():
    rag_service = RAGService()

    if rag_service.mode != "vector":
        print(
            "Nao foi possivel criar o indice vetorial. "
            "Instale chromadb e sentence-transformers no ambiente Python ativo."
        )
        print("Comando sugerido: pip install -r requirements.txt")
        return

    markdown_count = rag_service.load_markdown_documents()
    master_count = rag_service.load_master_data_documents()

    print("Indice RAG criado/atualizado com sucesso.")
    print(f"Documentos Markdown indexados: {markdown_count}")
    print(f"Documentos de MasterData indexados: {master_count}")
    print("Banco vetorial: chroma_db")


if __name__ == "__main__":
    main()
