# RAG Document Q&A System

A Retrieval-Augmented Generation (RAG) pipeline built with **LangGraph**, **LangChain**, **FAISS**, and **Flask**. Upload documents (PDFs, text files), and ask natural language questions — the system retrieves relevant context and generates grounded answers using an LLM.

## Architecture

```
User Question
     |
     v
[1. Retrieve] ---- FAISS vector store (semantic search, top-K chunks)
     |
     v
[2. Grade Documents] ---- LLM judges relevance of each chunk
     |                         |
     | (relevant)              | (irrelevant)
     v                         v
[3. Generate] ---- LLM    [5. Transform Query] ---- rewrite and retry
     |
     v
[4. Check Hallucination] ---- LLM verifies answer is grounded
     |
     v
   Answer + Sources
```

This is implemented as a **LangGraph StateGraph** where each box is a node and arrows are edges (including conditional edges for the relevance check).

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Orchestration | LangGraph | Explicit graph-based control flow with conditional routing |
| Document Loading | LangChain Loaders | Handles PDF, TXT, MD with metadata extraction |
| Chunking | RecursiveCharacterTextSplitter | Respects sentence/paragraph boundaries |
| Embeddings | HuggingFace sentence-transformers | Runs locally, no API key needed |
| Vector Store | FAISS | Fast similarity search, proven at scale |
| LLM | OpenAI GPT-4o-mini or local HuggingFace | Cloud or local, configurable |
| API | Flask + Flask-CORS | REST endpoints for upload, ingest, query |
| Frontend | React (CDN) | Single-file dashboard, no build step |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
# OR set USE_LOCAL_MODEL=true to run without an API key
```

### 3. Run the Flask server
```bash
cd src
python app.py
```
Server starts at `http://localhost:5000`

### 4. Open the dashboard
Open `dashboard/index.html` in your browser.

### 5. Or use the CLI
```bash
cd src

# Ingest documents
python cli.py ingest ../docs/

# Ask a question
python cli.py query "What is the main topic of the document?"

# Interactive mode
python cli.py interactive
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload a PDF/TXT/MD file |
| POST | `/ingest` | Process uploads into vector store |
| POST | `/query` | Ask a question (JSON: `{"question": "..."}`) |
| GET | `/status` | System status (index size, docs loaded) |
| GET | `/documents` | List uploaded files |
| DELETE | `/reset` | Clear everything and start fresh |

## Example Usage

```bash
# Upload a document
curl -F "file=@report.pdf" http://localhost:5000/upload

# Ingest into vector store
curl -X POST http://localhost:5000/ingest

# Ask a question
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the key findings?"}'
```

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion.py       # Document loading and chunking
│   ├── vector_store.py    # FAISS index management
│   ├── rag_graph.py       # LangGraph RAG pipeline (core)
│   ├── app.py             # Flask REST API
│   └── cli.py             # Command-line interface
├── dashboard/
│   └── index.html         # React frontend (single file)
├── uploads/               # Uploaded documents (created at runtime)
├── vector_store/          # FAISS index (created after ingestion)
├── docs/                  # Sample documents for testing
├── requirements.txt
├── .env.example
└── README.md
```

## How Each Module Works

### ingestion.py
- Loads PDFs (page by page) and text files using LangChain document loaders
- Splits documents into ~500-character chunks with 50-char overlap
- Uses RecursiveCharacterTextSplitter which tries paragraph > newline > space > character boundaries

### vector_store.py
- Generates 384-dimensional embeddings using `all-MiniLM-L6-v2` (runs locally on CPU)
- Builds a FAISS index for fast nearest-neighbor search
- Supports save/load to persist the index between sessions

### rag_graph.py (Core)
- Defines a LangGraph StateGraph with 5 nodes:
  1. **Retrieve**: Semantic search on FAISS (top-4 chunks)
  2. **Grade Documents**: LLM filters irrelevant chunks
  3. **Generate**: LLM produces answer from relevant context
  4. **Check Hallucination**: LLM verifies answer is grounded
  5. **Transform Query**: Rewrites query if no relevant docs found
- Conditional edges route between nodes based on relevance and hallucination checks

### app.py
- Flask REST API with 6 endpoints
- Manages global state (vector store, RAG graph, document metadata)
- Handles file uploads with validation and secure filenames

### dashboard/index.html
- Single-file React app (no build step, uses CDN)
- File upload with drag-and-drop
- Real-time status display
- Chat interface with source attribution

## Key Concepts for Interview

1. **RAG vs Fine-tuning**: RAG retrieves external knowledge at query time. Fine-tuning bakes knowledge into model weights. RAG is cheaper, more current, and auditable (you can see which sources were used).

2. **Why chunk?**: Embedding models have token limits (~512). Smaller chunks = more precise retrieval. Overlap prevents losing context at boundaries.

3. **Why grade documents?**: Not all retrieved chunks are relevant. Grading filters noise so the generator isn't misled by irrelevant context.

4. **Why check hallucination?**: LLMs can generate plausible but unsupported text. The hallucination check ensures the answer is grounded in retrieved sources.

5. **LangGraph vs LangChain chains**: LangGraph gives you explicit control flow with conditional routing. Chains are linear. Graphs handle branching (relevant vs irrelevant docs) and cycles (query rewriting).
