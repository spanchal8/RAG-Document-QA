"""
Vector Store Module
Creates and manages a FAISS vector index for semantic search.
Embeddings are generated using HuggingFace's sentence-transformers
(runs locally, no API key needed for embeddings).
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Initialize the embedding model.

    all-MiniLM-L6-v2 produces 384-dimensional vectors.
    It runs locally on CPU (no GPU or API key needed).
    Good balance of speed and quality for a demo project.

    How embeddings work:
    - Text goes in, a fixed-size vector comes out
    - Similar text produces vectors that are close together
    - FAISS uses these vectors to find the most relevant chunks
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings


def build_vector_store(chunks, embeddings):
    """
    Build a FAISS index from document chunks.

    FAISS (Facebook AI Similarity Search) is a library for
    efficient similarity search. It stores all chunk embeddings
    and can quickly find the top-K nearest neighbors to a query.

    Under the hood:
    1. Each chunk's text is passed through the embedding model
    2. The resulting vector is added to the FAISS index
    3. At query time, the query is also embedded
    4. FAISS finds the K closest vectors using L2 distance
    """
    vector_store = FAISS.from_documents(chunks, embeddings)
    print(f"Built FAISS index with {len(chunks)} vectors")
    return vector_store


def save_vector_store(vector_store, save_path="vector_store"):
    """Save the FAISS index to disk so we don't re-embed every time."""
    vector_store.save_local(save_path)
    print(f"Vector store saved to {save_path}/")


def load_vector_store(save_path="vector_store", embeddings=None):
    """Load a previously saved FAISS index."""
    if embeddings is None:
        embeddings = create_embedding_model()

    vector_store = FAISS.load_local(
        save_path, embeddings, allow_dangerous_deserialization=True
    )
    print(f"Loaded vector store from {save_path}/")
    return vector_store
