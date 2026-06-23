"""
vector_store.py
Handles splitting text into chunks, creating embeddings via Gemini,
and storing/searching them using FAISS.
"""

import os
import faiss
import numpy as np
from dotenv import load_dotenv
import google.generativeai as genai

import cache

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

EMBEDDING_MODEL = "models/gemini-embedding-001"


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """
    Split text into overlapping chunks.
    chunk_size: approx number of characters per chunk
    overlap: number of overlapping characters between consecutive chunks
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap  # move forward but keep overlap

    return [c for c in chunks if c]  # remove empty chunks


def embed_text(text: str) -> list[float]:
    """Get embedding vector for a single piece of text using Gemini.
    Checks Redis cache first to avoid redundant API calls on repeated text.
    """
    cached = cache.get_cached_embedding(text, EMBEDDING_MODEL)
    if cached is not None:
        return cached

    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document"
    )
    embedding = result["embedding"]

    cache.set_cached_embedding(text, EMBEDDING_MODEL, embedding)
    return embedding


def embed_chunks(chunks: list[str]) -> np.ndarray:
    """Embed a list of text chunks and return as a numpy array."""
    embeddings = [embed_text(chunk) for chunk in chunks]
    return np.array(embeddings, dtype="float32")


class VectorStore:
    """Wraps a FAISS index along with the original text chunks and their DB ids."""

    def __init__(self):
        self.index = None
        self.chunks = []
        self.chunk_ids = []  # parallel array: DB id for each chunk

    def build(self, chunks: list[str], chunk_ids: list[int] = None):
        """Build a FAISS index from a list of text chunks.
        chunk_ids: optional list of DB ids matching each chunk, for logging purposes.
        """
        self.chunks = chunks
        self.chunk_ids = chunk_ids if chunk_ids else list(range(len(chunks)))
        embeddings = embed_chunks(chunks)
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Embed the query and retrieve the top_k most relevant chunks.
        Returns a list of dicts: [{"id": chunk_id, "content": chunk_text}, ...]
        """
        if self.index is None:
            return []

        query_embedding = embed_text(query)
        query_vector = np.array([query_embedding], dtype="float32")

        distances, indices = self.index.search(query_vector, top_k)
        results = [
            {"id": self.chunk_ids[i], "content": self.chunks[i]}
            for i in indices[0] if i < len(self.chunks)
        ]
        return results
