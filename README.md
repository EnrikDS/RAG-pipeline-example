## 0) Prereqs (one-time)

Python 3.10+ (3.11 recommended)

Docker (for Qdrant)

Git, curl

## 1) Create project

pip install llama-index-core llama-index-readers-file llama-index-embeddings-huggingface \
            llama-index-llms-ollama qdrant-client fastapi uvicorn[standard] pydantic \
            sentence-transformers
pip install llama-index-vector-stores-qdrant

## 2) Start local LLM (Ollama)
Install Ollama (macOS/Linux/Windows from ollama.com), then pull an instruct model:
ollama pull llama3.1:8b-instruct-q5_0

Keep Ollama running in the background (ollama serve if needed).

## 3) Start Qdrant (vector DB)

docker run -p 6333:6333 -p 6334:6334 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

## 4) rag-thesis/
  data/                # put your PDFs here (e.g., thesis.pdf, papers/*.pdf)
  app.py               # FastAPI app
  ingest.py            # one-off ingestion script
  rag_pipeline.py      # core pipeline (retrieval + generation)

## 5) Core RAG pipeline (retrieval + generate)
rag_pipeline.py

## 6) Ingest your thesis + docs
run it
python ingest.py

## 7) Add a reranker (optional but recommended)

Reranking often improves answer quality. Add this to rag_pipeline.py if you want a local reranker (e.g., bge-reranker-v2-m3)

## 8) Minimal API for your team
Run the API:

uvicorn app:app --reload --port 8000

Test: curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question":"Summarise the main contributions of my thesis to XYZ."}'


## Architecture of the system
### (1) Documents ingestion

You dropped your thesis PDF into data, ingest.py loads it (page by page).

We split pages into smaller “nodes” (chunks). Each node = a few paragraphs.

For each node:

we generate an embedding vector (a numeric representation of meaning),

we store both the text and metadata (page number, filename, etc.).

Result: your thesis becomes ~hundreds of semantic chunks we can search efficiently.

### 2) Vector DB (Qdrant)

Qdrant is a local vector database.

Each chunk is stored as:

id

vector (the embedding)

payload (text, page number, etc.)

Qdrant builds an index so that “find the 10 most similar chunks to this question” is very fast.

So Qdrant is basically your “memory”. When you ask a question, we don’t scan the full PDF. We ask Qdrant: “Which chunks sound most related to this question?”

### (3) Retriever

When you POST /query with "question": "Summarise the main contributions of my thesis", we:

Embed that question into a vector (same embedding model).

Ask Qdrant for the top K nearest chunks.

Get back candidate chunks.

This step is “vectory”: purely semantic similarity.

### (New) Reranker on CPU

Raw similarity can still give garbage (like Acknowledgements).

So we run a cross-encoder reranker:

This model looks at (question, chunk_text) pairs and scores relevance more precisely.

We then keep the best few chunks.

This step is “relevance boost.”

We also add a keyword filter to throw away obvious noise like “Agradecimientos.”

### 5) Answer synthesis (LLM via Ollama)

Now we take only the top chunks and feed them to your local LLM (llama3.1:8b-instruct-q5_0-gpu10-ctx2k).

We wrap those chunks in a prompt and say:

“Using only this info, answer the user.”

The LLM writes the final summary.

This step is “write like a human.”

### (6) FastAPI wrapper

Your app.py exposes /query.

Startup code loads:

embeddings model (CPU),

Qdrant client,

Ollama-backed LLM (GPU).

When you hit /query, we run the pipeline and return JSON.

This step is “serve it to the outside world.”