"""
CLI Interface for the RAG Pipeline
Quick way to test the system without starting the Flask server.

Usage:
    python cli.py ingest ./docs/          # Ingest all files in a directory
    python cli.py ingest ./report.pdf     # Ingest a single file
    python cli.py query "What is X?"      # Ask a question
    python cli.py interactive             # Interactive Q&A loop
"""

import sys
import os
from ingestion import load_document, load_directory, chunk_documents
from vector_store import create_embedding_model, build_vector_store, save_vector_store, load_vector_store
from rag_graph import build_rag_graph, query_rag

VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "..", "vector_store")


def ingest(path):
    """Ingest documents from a file or directory."""
    print(f"Loading documents from: {path}")

    if os.path.isdir(path):
        docs = load_directory(path)
    else:
        docs = load_document(path)
        print(f"Loaded: {os.path.basename(path)} ({len(docs)} pages/sections)")

    if not docs:
        print("No documents found.")
        return

    chunks = chunk_documents(docs)
    embeddings = create_embedding_model()
    vector_store = build_vector_store(chunks, embeddings)
    save_vector_store(vector_store, VECTOR_STORE_DIR)
    print("Ingestion complete. Ready for queries.")


def query(question):
    """Ask a single question."""
    embeddings = create_embedding_model()
    vector_store = load_vector_store(VECTOR_STORE_DIR, embeddings)
    rag_app = build_rag_graph(vector_store)

    result = query_rag(rag_app, question)

    print(f"\nQuestion: {result['question']}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources used: {result['num_sources']}")
    for i, src in enumerate(result['sources'], 1):
        print(f"  [{i}] {src['source']} (page {src['page']})")
        print(f"      {src['content_preview'][:100]}...")


def interactive():
    """Interactive Q&A loop."""
    print("Loading vector store...")
    embeddings = create_embedding_model()
    vector_store = load_vector_store(VECTOR_STORE_DIR, embeddings)
    rag_app = build_rag_graph(vector_store)
    print("Ready! Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        result = query_rag(rag_app, question)
        print(f"\nAssistant: {result['answer']}")
        print(f"  ({result['num_sources']} sources used)\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python cli.py ingest <path>       # Ingest documents")
        print("  python cli.py query <question>     # Ask a question")
        print("  python cli.py interactive          # Interactive mode")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest" and len(sys.argv) > 2:
        ingest(sys.argv[2])
    elif command == "query" and len(sys.argv) > 2:
        query(" ".join(sys.argv[2:]))
    elif command == "interactive":
        interactive()
    else:
        print(f"Unknown command: {command}")
