"""
Document Ingestion Module
Loads PDFs and text files, splits them into chunks for embedding.
Uses LangChain's RecursiveCharacterTextSplitter for intelligent chunking
that respects sentence boundaries.
"""

import os
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_document(file_path: str):
    """
    Load a single document (PDF or text) and return LangChain Document objects.
    Each page/section becomes a separate Document with metadata.
    """
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .pdf, .txt, or .md")

    documents = loader.load()

    # Tag each document with its source filename
    for doc in documents:
        doc.metadata["source"] = os.path.basename(file_path)

    return documents


def load_directory(dir_path: str):
    """
    Load all supported documents from a directory.
    Returns a flat list of Document objects from all files.
    """
    all_docs = []
    supported = (".pdf", ".txt", ".md")

    for file_name in os.listdir(dir_path):
        if Path(file_name).suffix.lower() in supported:
            full_path = os.path.join(dir_path, file_name)
            try:
                docs = load_document(full_path)
                all_docs.extend(docs)
                print(f"Loaded: {file_name} ({len(docs)} pages/sections)")
            except Exception as e:
                print(f"Skipped {file_name}: {e}")

    print(f"Total documents loaded: {len(all_docs)}")
    return all_docs


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Split documents into smaller chunks for embedding.

    Why chunk?
    - Embedding models have token limits (typically 512 tokens)
    - Smaller chunks = more precise retrieval
    - Overlap ensures we don't lose context at chunk boundaries

    RecursiveCharacterTextSplitter tries to split on:
    1. Double newlines (paragraph boundaries)
    2. Single newlines
    3. Spaces
    4. Characters (last resort)
    This preserves semantic meaning better than fixed-size splitting.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks
