"""
Flask REST API
Exposes the RAG pipeline as HTTP endpoints.
Handles document upload, ingestion, and querying.

Endpoints:
    POST /upload       - Upload a PDF or text file
    POST /ingest       - Process uploaded files into the vector store
    POST /query        - Ask a question against the ingested documents
    GET  /status       - Check system status (docs loaded, index size)
    GET  /documents    - List all ingested documents
    DELETE /reset      - Clear the vector store and start fresh
"""

import os
import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from ingestion import load_document, load_directory, chunk_documents
from vector_store import create_embedding_model, build_vector_store, save_vector_store, load_vector_store
from rag_graph import build_rag_graph, query_rag

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "..", "vector_store")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global state
state = {
    "vector_store": None,
    "rag_app": None,
    "embeddings": None,
    "documents_loaded": [],
    "total_chunks": 0,
    "last_ingestion": None
}


def initialize():
    """Load embedding model and existing vector store if available."""
    state["embeddings"] = create_embedding_model()

    if os.path.exists(VECTOR_STORE_DIR):
        try:
            state["vector_store"] = load_vector_store(VECTOR_STORE_DIR, state["embeddings"])
            state["rag_app"] = build_rag_graph(state["vector_store"])
            print("Loaded existing vector store")
        except Exception as e:
            print(f"No existing vector store found: {e}")


@app.route("/upload", methods=["POST"])
def upload_file():
    """
    Upload a document file.
    Accepts PDF, TXT, and MD files via multipart form data.
    Files are saved to the uploads directory for later ingestion.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    allowed_ext = (".pdf", ".txt", ".md")
    if not file.filename.lower().endswith(allowed_ext):
        return jsonify({"error": f"Unsupported file type. Use: {allowed_ext}"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    return jsonify({
        "message": f"Uploaded {filename}",
        "filename": filename,
        "size_bytes": os.path.getsize(filepath)
    })


@app.route("/ingest", methods=["POST"])
def ingest_documents():
    """
    Process all uploaded documents:
    1. Load each file
    2. Split into chunks
    3. Generate embeddings
    4. Build/update FAISS index

    This is the expensive step (embedding generation).
    Only needs to run when new documents are added.
    """
    try:
        # Load all documents from upload directory
        all_docs = load_directory(UPLOAD_DIR)

        if not all_docs:
            return jsonify({"error": "No documents found in uploads/"}), 400

        # Chunk the documents
        chunk_size = int(request.json.get("chunk_size", 500)) if request.json else 500
        chunk_overlap = int(request.json.get("chunk_overlap", 50)) if request.json else 50
        chunks = chunk_documents(all_docs, chunk_size, chunk_overlap)

        # Build vector store
        state["vector_store"] = build_vector_store(chunks, state["embeddings"])
        save_vector_store(state["vector_store"], VECTOR_STORE_DIR)

        # Build RAG graph with new vector store
        state["rag_app"] = build_rag_graph(state["vector_store"])

        # Track metadata
        state["documents_loaded"] = list(set(
            doc.metadata.get("source", "unknown") for doc in all_docs
        ))
        state["total_chunks"] = len(chunks)
        state["last_ingestion"] = datetime.now().isoformat()

        return jsonify({
            "message": "Ingestion complete",
            "documents_processed": len(state["documents_loaded"]),
            "total_chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "document_names": state["documents_loaded"]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/query", methods=["POST"])
def query():
    """
    Ask a question against the ingested documents.
    The RAG pipeline retrieves relevant chunks, grades them,
    generates an answer, and checks for hallucination.

    Request body: { "question": "your question here" }
    """
    if state["rag_app"] is None:
        return jsonify({
            "error": "No documents ingested yet. Upload files and call /ingest first."
        }), 400

    data = request.json
    if not data or "question" not in data:
        return jsonify({"error": "Provide a 'question' in request body"}), 400

    question = data["question"]

    try:
        result = query_rag(state["rag_app"], question)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/status", methods=["GET"])
def status():
    """Check system status: what's loaded, index size, etc."""
    return jsonify({
        "initialized": state["vector_store"] is not None,
        "documents_loaded": state["documents_loaded"],
        "total_chunks": state["total_chunks"],
        "last_ingestion": state["last_ingestion"],
        "rag_ready": state["rag_app"] is not None
    })


@app.route("/documents", methods=["GET"])
def list_documents():
    """List all files in the uploads directory."""
    files = []
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            filepath = os.path.join(UPLOAD_DIR, f)
            files.append({
                "filename": f,
                "size_bytes": os.path.getsize(filepath)
            })
    return jsonify({"documents": files})


@app.route("/reset", methods=["DELETE"])
def reset():
    """Clear vector store and uploaded files. Fresh start."""
    import shutil

    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)

    # Clear uploads
    for f in os.listdir(UPLOAD_DIR):
        os.remove(os.path.join(UPLOAD_DIR, f))

    state["vector_store"] = None
    state["rag_app"] = None
    state["documents_loaded"] = []
    state["total_chunks"] = 0
    state["last_ingestion"] = None

    return jsonify({"message": "System reset. Upload new documents to start."})


if __name__ == "__main__":
    initialize()
    app.run(host="0.0.0.0", port=5000, debug=True)
