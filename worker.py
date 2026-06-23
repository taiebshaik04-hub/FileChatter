"""
worker.py
The consumer/worker process for FileChatter's async document processing.

Listens to the RabbitMQ queue, picks up upload jobs, does the heavy lifting
(extraction + chunking + embedding + FAISS indexing), and updates SQL status.

Run this in a SEPARATE terminal window, alongside `uvicorn main:app --reload`:
    python worker.py

You can run multiple copies of this script in multiple terminals to process
jobs in parallel - RabbitMQ will distribute jobs across them automatically.
"""

import json
import io
import logging
import pika

from extract import extract_text
from transcribe import is_audio_or_video, transcribe_audio
from vector_store import chunk_text, VectorStore
import database as db
from queue_config import get_connection, QUEUE_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [worker] %(message)s"
)
logger = logging.getLogger("filechatter-worker")

# Same in-memory cache pattern as main.py.
# NOTE: In a real multi-process production setup, this would need to be a
# shared store (Redis, or a persistent vector DB) since each worker process
# has its own memory space. For this single-worker setup it's fine.
VECTOR_STORE_CACHE = {}


def process_document(document_id: int, file_path: str, filename: str):
    """Do the actual extraction + chunking + embedding work for one document."""
    logger.info(f"Processing document_id={document_id} ({filename})")

    db.update_document_status(document_id, status="processing")

    try:
        if is_audio_or_video(filename):
            # Assembly AI works directly on the file already saved to disk
            # by main.py's upload-async endpoint - no extra temp file needed here.
            text = transcribe_audio(file_path)
        else:
            with open(file_path, "rb") as f:
                file_bytes = f.read()

            # Real file handles have a read-only .name attribute, so we can't just
            # set f.name = filename on them directly. Wrap the bytes in BytesIO
            # instead, which DOES allow setting a custom .name (extract_text
            # dispatches on this attribute to pick the right parser).
            file_like = io.BytesIO(file_bytes)
            file_like.name = filename
            text = extract_text(file_like)

        if not text:
            raise ValueError("No extractable text found in file.")

        chunks = chunk_text(text)
        db.insert_chunks(document_id, chunks)

        # Build the vector index using chunk text + their real DB ids
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (document_id,)
            )
            rows = cursor.fetchall()
            chunk_ids = [row["id"] for row in rows]
            chunk_contents = [row["content"] for row in rows]

        store = VectorStore()
        store.build(chunk_contents, chunk_ids)
        VECTOR_STORE_CACHE[document_id] = store

        db.update_document_status(
            document_id, status="ready",
            char_count=len(text), chunk_count=len(chunks)
        )
        logger.info(f"Finished document_id={document_id}: {len(chunks)} chunks, status=ready")

    except Exception as e:
        logger.exception(f"Failed to process document_id={document_id}")
        db.update_document_status(document_id, status="failed", error_message=str(e))


def callback(ch, method, properties, body):
    """Called automatically by pika whenever a new message arrives on the queue."""
    job = json.loads(body)
    logger.info(f"Received job: {job}")

    try:
        process_document(job["document_id"], job["file_path"], job["filename"])
        ch.basic_ack(delivery_tag=method.delivery_tag)  # tell RabbitMQ: job done, remove from queue
    except Exception:
        logger.exception("Unexpected error in callback - rejecting message")
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)


def main():
    db.init_db()

    connection = get_connection()
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)

    # Only give this worker 1 unacknowledged message at a time -
    # ensures fair distribution if you run multiple worker processes
    channel.basic_qos(prefetch_count=1)
    channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback)

    logger.info("Worker started. Waiting for document processing jobs...")
    logger.info("Press CTRL+C to stop.")

    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        logger.info("Worker stopped by user.")
        channel.stop_consuming()
        connection.close()


if __name__ == "__main__":
    main()
