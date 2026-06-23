"""
database.py
SQLite schema + connection helpers for FileChatter backend.
Tracks documents, their chunks, and every query/answer for evaluation logging.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = "filechatter.db"


def init_db():
    """Create tables if they don't already exist. Call once at startup."""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                upload_time TEXT NOT NULL,
                char_count INTEGER,
                chunk_count INTEGER,
                status TEXT DEFAULT 'pending',
                error_message TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT,
                retrieved_chunk_ids TEXT,
                latency_ms INTEGER,
                status TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
        """)

        conn.commit()


@contextmanager
def get_connection():
    """Context manager for a SQLite connection - ensures it's always closed."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def insert_document(filename: str, char_count: int = 0, chunk_count: int = 0, status: str = "pending") -> int:
    """Insert a new document record, return its id."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO documents (filename, upload_time, char_count, chunk_count, status) VALUES (?, ?, ?, ?, ?)",
            (filename, datetime.utcnow().isoformat(), char_count, chunk_count, status)
        )
        conn.commit()
        return cursor.lastrowid


def update_document_status(document_id: int, status: str, char_count: int = None,
                            chunk_count: int = None, error_message: str = None):
    """Update a document's processing status - used by the async worker."""
    with get_connection() as conn:
        cursor = conn.cursor()
        if char_count is not None and chunk_count is not None:
            cursor.execute(
                "UPDATE documents SET status = ?, char_count = ?, chunk_count = ?, error_message = ? WHERE id = ?",
                (status, char_count, chunk_count, error_message, document_id)
            )
        else:
            cursor.execute(
                "UPDATE documents SET status = ?, error_message = ? WHERE id = ?",
                (status, error_message, document_id)
            )
        conn.commit()


def insert_chunks(document_id: int, chunks: list[str]):
    """Insert all chunks for a document."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.executemany(
            "INSERT INTO chunks (document_id, chunk_index, content) VALUES (?, ?, ?)",
            [(document_id, i, chunk) for i, chunk in enumerate(chunks)]
        )
        conn.commit()


def insert_query_log(document_id: int, question: str, answer: str,
                      retrieved_chunk_ids: str, latency_ms: int,
                      status: str, error_message: str = None) -> int:
    """Log a query + answer + metadata for evaluation/experiment tracking."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO queries
               (document_id, question, answer, retrieved_chunk_ids, latency_ms, status, error_message, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (document_id, question, answer, retrieved_chunk_ids, latency_ms,
             status, error_message, datetime.utcnow().isoformat())
        )
        conn.commit()
        return cursor.lastrowid


def get_query_history(document_id: int = None, limit: int = 50):
    """Fetch recent query logs, optionally filtered by document."""
    with get_connection() as conn:
        cursor = conn.cursor()
        if document_id:
            cursor.execute(
                "SELECT * FROM queries WHERE document_id = ? ORDER BY created_at DESC LIMIT ?",
                (document_id, limit)
            )
        else:
            cursor.execute(
                "SELECT * FROM queries ORDER BY created_at DESC LIMIT ?",
                (limit,)
            )
        return [dict(row) for row in cursor.fetchall()]


def get_document(document_id: int):
    """Fetch a single document's metadata."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM documents WHERE id = ?", (document_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_chunks_by_ids(chunk_ids: list[int]):
    """Fetch specific chunks by their ids (used to reconstruct context for an answer)."""
    if not chunk_ids:
        return []
    with get_connection() as conn:
        cursor = conn.cursor()
        placeholders = ",".join("?" * len(chunk_ids))
        cursor.execute(f"SELECT * FROM chunks WHERE id IN ({placeholders})", chunk_ids)
        return [dict(row) for row in cursor.fetchall()]
