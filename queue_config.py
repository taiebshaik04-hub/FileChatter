"""
queue_config.py
Shared RabbitMQ connection settings and helper functions for FileChatter.
Used by both main.py (producer) and worker.py (consumer).
"""

import pika
import json

RABBITMQ_HOST = "localhost"
QUEUE_NAME = "document_processing"


def get_connection():
    """Create a new connection to the local RabbitMQ broker."""
    return pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST))


def publish_job(document_id: int, file_path: str, filename: str):
    """
    Publish a 'process this document' job to the queue.
    Called by FastAPI (the producer) right after saving the uploaded file.
    """
    connection = get_connection()
    channel = connection.channel()

    # durable=True means the queue survives a RabbitMQ restart
    channel.queue_declare(queue=QUEUE_NAME, durable=True)

    message = json.dumps({
        "document_id": document_id,
        "file_path": file_path,
        "filename": filename
    })

    channel.basic_publish(
        exchange="",
        routing_key=QUEUE_NAME,
        body=message,
        properties=pika.BasicProperties(
            delivery_mode=2,  # makes the message persistent (survives broker restart)
        )
    )

    connection.close()
