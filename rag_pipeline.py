# rag_pipeline.py
from typing import List, Dict, Any
from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import PyMuPDFReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

from sentence_transformers import CrossEncoder
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from operator import itemgetter
from llama_index.core.prompts import PromptTemplate
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.postprocessor import KeywordNodePostprocessor
from dataclasses import dataclass

# --- Global settings (models you can easily change) ---
EMBED_MODEL = "BAAI/bge-m3"            # strong multilingual embedding
LLM_MODEL   = "llama3.1:8b-instruct-q5_0-gpu10-ctx2k"

SUMMARY_PROMPT = PromptTemplate(
    "You are helping the author summarise the main technical contributions of their PhD thesis.\n"
    "Requirements:\n"
    " - ONLY use the provided context. Do not invent sections that aren't in context.\n"
    " - Ignore acknowledgements, prefaces, and table of contents.\n"
    " - Return 3 to 5 bullet points.\n"
    " - Each bullet should be one sentence, direct, and specific.\n"
    " - Do not include meta-comments like 'based on the provided context'.\n\n"
    "Context:\n{context_str}\n\n"
    "Question:\n{query_str}\n\n"
    "Answer (bullet points):\n"
)

def build_settings():
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL, device="cpu" ) #to save ram
    Settings.llm = Ollama(
    model=LLM_MODEL,
    request_timeout=120,
    # You can omit additional_kwargs because you baked params into the model,
    # but keeping them here makes it explicit:
    additional_kwargs={"num_gpu": 10, "num_ctx": 2048}
)
    Settings.node_parser = SentenceSplitter(chunk_size=1200, chunk_overlap=150)

def get_qdrant_vector_store(collection_name: str = "rag_thesis"):
    client = QdrantClient(host="localhost", port=6333)
    return QdrantVectorStore(client=client, collection_name=collection_name)

def build_index(documents):
    vs = get_qdrant_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vs)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    return index

def load_documents(paths: List[str]) -> Any:
    # Mix directory + individual files; PyMuPDFReader is robust for PDFs
    docs = []
    for p in paths:
        if p.endswith(".pdf"):
            reader = PyMuPDFReader()
            docs.extend(reader.load(file_path=p))
        else:
            # load all files in a directory (PDFs, text, markdown, etc.)
            docs.extend(SimpleDirectoryReader(input_dir=p, recursive=True).load_data())
    return docs

def rag_query(question: str):
    qe = get_query_engine(top_k=12, rerank_top_n=5)
    result = qe.query(question)
    return result

# 1. Reranker stays CPU so it doesn't fight Ollama for VRAM
class LocalReranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3"):
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, nodes, top_n: int = 4):
        pairs = [[query, n.get_content()] for n in nodes]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(nodes, scores), key=itemgetter(1), reverse=True)
        return [n for n, _ in ranked[:top_n]]

@dataclass
class QueryBundle:
    query_str: str
# 2. This prompt forces clean bullet points and stops the waffle
SUMMARY_PROMPT = PromptTemplate(
    "You are helping the author summarise the main technical contributions of their PhD thesis.\n"
    "Requirements:\n"
    " - ONLY use the provided context. Do not invent things that are not explicitly stated.\n"
    " - Ignore acknowledgements, prefaces, and table of contents.\n"
    " - Return 3 to 5 bullet points.\n"
    " - Each bullet: one sentence, clear, specific.\n"
    " - Do not include meta-comments like 'based on the provided context'.\n\n"
    "Context:\n{context_str}\n\n"
    "Question:\n{query_str}\n\n"
    "Answer (bullet points):\n"
)

def get_query_engine(top_k: int = 12, rerank_top_n: int = 5):
    # Build an index view that points to your existing Qdrant collection
    vs = get_qdrant_vector_store()
    index = VectorStoreIndex.from_vector_store(vs)

    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
    reranker = LocalReranker()

    # Keyword filter to kill obvious junk like acknowledgements / contents
    keyword_filter = KeywordNodePostprocessor(
        required_keywords=[
            "contribution", "contributions",
            "aportación", "aportaciones",
            "contribución", "contribuciones",
            "main contributions",
            "principales aportaciones",
        ],
        exclude_keywords=[
            "Acknowledgements", "Agradecimientos",
            "Contents", "Índice", "Table of contents"
        ],
    )

    # Build the response synthesizer once so we don't recreate every call
    synthesizer = get_response_synthesizer(
        response_mode="compact",
        text_qa_template=SUMMARY_PROMPT,
    )

    def custom_query(user_query: str):
        # 1. Initial semantic retrieval from Qdrant
        nodes = retriever.retrieve(user_query)

        # 2. Drop obvious noise
        
        query_bundle = QueryBundle(query_str=user_query)
        #nodes = keyword_filter.postprocess_nodes(nodes, query_bundle=query_bundle)

        # 3. Rerank remaining nodes with cross-encoder
        if len(nodes) > rerank_top_n:
            nodes = reranker.rerank(user_query, nodes, top_n=rerank_top_n)

        # 4. Ask LLM to summarise using ONLY these nodes
        response = synthesizer.synthesize(query=user_query, nodes=nodes)

        # 5. Build a nice structured return:
        answer_text = str(response).strip()
        citations = []
        for n in response.source_nodes:
            citations.append({
                "page": n.metadata.get("page_label"),
                "file": n.metadata.get("file_name"),
                "snippet": n.text[:200].replace("\n", " "),
            })

        return {
            "answer_bullets": answer_text,
            "citations": citations,
        }

    class QE:
        def query(self, q: str):
            return custom_query(q)

    return QE()