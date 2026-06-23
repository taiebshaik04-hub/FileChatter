"""
main.py
FileChatter Backend - FastAPI version.

Endpoints:
  POST /documents/upload   - upload a PDF/DOCX/TXT, extract + chunk + embed + index
  POST /documents/{id}/ask - ask a question about a previously uploaded document
  GET  /documents/{id}     - get document metadata
  GET  /documents/{id}/history - get query history for a document
  GET  /health              - basic health check

Run with: uvicorn main:app --reload
Docs available at: http://localhost:8000/docs
"""

import io
import os
import time
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from extract import extract_text
from transcribe import is_audio_or_video, transcribe_audio
from vector_store import chunk_text, VectorStore
from rag import generate_answer, generate_summary, generate_faqs
import database as db
from queue_config import publish_job
import cache

# --- Logging setup (basic observability) ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("filechatter")

app = FastAPI(
    title="FileChatter API",
    description="RAG-powered document Q&A backend",
    version="1.0.0"
)

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory cache of VectorStore objects, keyed by document_id.
# Tradeoff note: this means vector indexes don't survive a server restart.
# In a real production system, this would be a persistent vector DB
# (Qdrant/Chroma) instead of an in-memory FAISS index per process.
VECTOR_STORE_CACHE: dict[int, VectorStore] = {}


@app.on_event("startup")
def startup():
    db.init_db()
    logger.info("Database initialized. FileChatter API ready.")


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/cache-stats")
def cache_stats():
    """View Redis embedding cache statistics - hits, misses, total cached keys."""
    return cache.get_cache_stats()


@app.post("/documents/upload-async")
async def upload_document_async(file: UploadFile = File(...)):
    """
    Async version of upload: saves the file, queues a background processing job
    via RabbitMQ, and returns immediately (202 Accepted) instead of blocking.

    A separate worker process (worker.py) must be running to actually pick up
    and process the job. Poll GET /documents/{id} to check when status becomes 'ready'.
    """
    logger.info(f"Async upload received: {file.filename}")

    # Save the file to disk so the worker (a separate process) can read it.
    # Using a uuid prefix avoids filename collisions between uploads.
    safe_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, safe_name)

    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    # Create the document record up front with status='pending'
    document_id = db.insert_document(file.filename, status="pending")

    try:
        publish_job(document_id, file_path, file.filename)
    except Exception as e:
        logger.exception("Failed to publish job to RabbitMQ")
        db.update_document_status(document_id, status="failed", error_message=str(e))
        raise HTTPException(
            status_code=502,
            detail=f"Failed to queue document for processing (is RabbitMQ running?): {e}"
        )

    logger.info(f"Job queued for document_id={document_id}")

    return {
        "document_id": document_id,
        "filename": file.filename,
        "status": "pending",
        "message": "Document queued for processing. Poll GET /documents/{document_id} to check status."
    }


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document, audio, or video file: extract/transcribe text,
    chunk it, embed it, and build a searchable index.
    """
    start_time = time.time()
    logger.info(f"Upload started: {file.filename}")

    contents = await file.read()

    if is_audio_or_video(file.filename):
        # Assembly AI needs a real file on disk, not an in-memory buffer.
        temp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{file.filename}")
        with open(temp_path, "wb") as f:
            f.write(contents)

        try:
            text = transcribe_audio(temp_path)
        except Exception as e:
            logger.exception(f"Transcription failed for {file.filename}")
            raise HTTPException(status_code=502, detail=f"Transcription failed: {e}")
        finally:
            # Clean up the temp file - we only need the transcript text from here on
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        # Read file into memory and wrap so extract_text() can use it like a file object
        file_like = io.BytesIO(contents)
        file_like.name = file.filename

        try:
            text = extract_text(file_like)
        except ValueError as e:
            logger.error(f"Unsupported file type: {file.filename}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.exception(f"Extraction failed for {file.filename}")
            raise HTTPException(status_code=500, detail=f"Failed to extract text: {e}")

    if not text:
        raise HTTPException(status_code=400, detail="No extractable text found in file.")

    chunks = chunk_text(text)

    # Persist document + chunks to SQL first, so we have stable chunk IDs
    document_id = db.insert_document(file.filename, len(text), len(chunks))
    db.insert_chunks(document_id, chunks)

    # Build vector index using the chunk text + matching DB ids
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,)
        )
        rows = cursor.fetchall()
        chunk_ids = [row["id"] for row in rows]
        chunk_contents = [row["content"] for row in rows]

    try:
        store = VectorStore()
        store.build(chunk_contents, chunk_ids)
        VECTOR_STORE_CACHE[document_id] = store
    except Exception as e:
        logger.exception(f"Embedding/index build failed for document {document_id}")
        raise HTTPException(status_code=502, detail=f"Failed to build vector index: {e}")

    elapsed_ms = int((time.time() - start_time) * 1000)
    logger.info(f"Upload complete: doc_id={document_id}, chunks={len(chunks)}, took={elapsed_ms}ms")

    return {
        "document_id": document_id,
        "filename": file.filename,
        "char_count": len(text),
        "chunk_count": len(chunks),
        "processing_time_ms": elapsed_ms
    }


@app.post("/documents/{document_id}/ask")
def ask_question(document_id: int, request: AskRequest):
    """Ask a question about a previously uploaded document. Logs the query for evaluation."""
    start_time = time.time()

    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    store = VECTOR_STORE_CACHE.get(document_id)
    if not store:
        # Tradeoff note: FAISS index lives in-memory, per-process.
        # Documents processed by upload-async are indexed inside worker.py's
        # own process memory, NOT main.py's - so they won't appear here.
        # This is a deliberate architectural limitation to be upfront about:
        # in production, the vector index would live in a shared, persistent
        # store (Qdrant/Chroma) so any process can read it, not just the one
        # that built it.
        raise HTTPException(
            status_code=409,
            detail=(
                "Vector index not available in this process for this document. "
                "If uploaded via /documents/upload-async, query the worker's own "
                "API instead, or re-upload via /documents/upload (synchronous) "
                "for this endpoint to work. Server restarts also clear this cache."
            )
        )

    try:
        results = store.search(request.question, top_k=request.top_k)
        answer = generate_answer(request.question, results)
        status = "success"
        error_message = None
    except Exception as e:
        logger.exception(f"Query failed for document {document_id}")
        results = []
        answer = None
        status = "error"
        error_message = str(e)

    elapsed_ms = int((time.time() - start_time) * 1000)
    retrieved_ids = ",".join(str(r["id"]) for r in results) if results else ""

    db.insert_query_log(
        document_id=document_id,
        question=request.question,
        answer=answer,
        retrieved_chunk_ids=retrieved_ids,
        latency_ms=elapsed_ms,
        status=status,
        error_message=error_message
    )

    if status == "error":
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {error_message}")

    return {
        "document_id": document_id,
        "question": request.question,
        "answer": answer,
        "retrieved_chunk_ids": [r["id"] for r in results],
        "latency_ms": elapsed_ms
    }


@app.get("/documents/{document_id}")
def get_document_info(document_id: int):
    """Get metadata for a document."""
    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@app.get("/documents/{document_id}/history")
def get_history(document_id: int, limit: int = 20):
    """Get recent query history for a document - useful for evaluation/experiment tracking."""
    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return db.get_query_history(document_id=document_id, limit=limit)


@app.post("/documents/{document_id}/summary")
def get_summary(document_id: int):
    """Generate a summary of the entire document using Gemini."""
    start_time = time.time()

    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Reconstruct full text from stored chunks
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,)
        )
        rows = cursor.fetchall()
        full_text = "\n".join(row["content"] for row in rows)

    if not full_text:
        raise HTTPException(status_code=404, detail="No content found for this document.")

    try:
        summary = generate_summary(full_text)
    except Exception as e:
        logger.exception(f"Summary generation failed for document {document_id}")
        raise HTTPException(status_code=500, detail=f"Failed to generate summary: {e}")

    elapsed_ms = int((time.time() - start_time) * 1000)
    logger.info(f"Summary generated for doc_id={document_id}, took={elapsed_ms}ms")

    # Log summary request as a special query entry for tracking
    db.insert_query_log(
        document_id=document_id,
        question="[SUMMARY REQUEST]",
        answer=summary,
        retrieved_chunk_ids="all",
        latency_ms=elapsed_ms,
        status="success"
    )

    return {
        "document_id": document_id,
        "filename": document["filename"],
        "summary": summary,
        "latency_ms": elapsed_ms
    }


class FAQRequest(BaseModel):
    num_questions: int = 5


@app.post("/documents/{document_id}/faqs")
def get_faqs(document_id: int, request: FAQRequest = FAQRequest()):
    """Generate FAQs from the document - useful for knowledge base creation."""
    start_time = time.time()

    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Reconstruct full text from stored chunks
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,)
        )
        rows = cursor.fetchall()
        full_text = "\n".join(row["content"] for row in rows)

    if not full_text:
        raise HTTPException(status_code=404, detail="No content found for this document.")

    try:
        faqs = generate_faqs(full_text, num_questions=request.num_questions)
    except Exception as e:
        logger.exception(f"FAQ generation failed for document {document_id}")
        raise HTTPException(status_code=500, detail=f"Failed to generate FAQs: {e}")

    elapsed_ms = int((time.time() - start_time) * 1000)
    logger.info(f"FAQs generated for doc_id={document_id}, took={elapsed_ms}ms")

    # Log FAQ request for tracking
    db.insert_query_log(
        document_id=document_id,
        question=f"[FAQ REQUEST - {request.num_questions} questions]",
        answer=faqs,
        retrieved_chunk_ids="all",
        latency_ms=elapsed_ms,
        status="success"
    )

    return {
        "document_id": document_id,
        "filename": document["filename"],
        "num_questions": request.num_questions,
        "faqs": faqs,
        "latency_ms": elapsed_ms
    }
