# ingest.py
from rag_pipeline import build_settings, load_documents, build_index

if __name__ == "__main__":
    build_settings()
    # Put your PDFs in ./data; add extra folders as needed
    docs = load_documents(["data"])
    index = build_index(docs)
    print(f"Ingested {len(docs)} documents into Qdrant.")

