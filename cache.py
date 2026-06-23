"""
cache.py
Redis-backed embedding cache for FileChatter.

Before calling the Gemini embedding API for a chunk of text, we check Redis
first using a hash of the text as the key. If found, we reuse the cached
embedding instead of making an API call - this saves quota, cost, and latency
on repeated or duplicate content (e.g. re-uploading the same document, or
shared boilerplate text across documents).
"""

import hashlib
import json
import logging
import redis

logger = logging.getLogger("filechatter")

REDIS_HOST = "localhost"
REDIS_PORT = 6379
CACHE_TTL_SECONDS = 60 * 60 * 24 * 7  # cache embeddings for 7 days

_client = None


def get_client():
    """Lazily create and reuse a single Redis client connection."""
    global _client
    if _client is None:
        _client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    return _client


def _make_key(text: str, model: str) -> str:
    """Build a stable cache key from the text content + model name.
    Hashing avoids extremely long keys and handles any characters safely.
    """
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"embedding:{model}:{text_hash}"


def get_cached_embedding(text: str, model: str):
    """Return a cached embedding for this exact text, or None if not cached."""
    try:
        client = get_client()
        key = _make_key(text, model)
        cached = client.get(key)
        if cached:
            return json.loads(cached)
        return None
    except redis.exceptions.ConnectionError:
        # Tradeoff note: if Redis is down, we degrade gracefully and just
        # treat it as a cache miss rather than crashing the whole pipeline.
        logger.warning("Redis unavailable - skipping cache lookup, will call API directly.")
        return None


def set_cached_embedding(text: str, model: str, embedding: list):
    """Store an embedding in the cache for future reuse."""
    try:
        client = get_client()
        key = _make_key(text, model)
        client.set(key, json.dumps(embedding), ex=CACHE_TTL_SECONDS)
    except redis.exceptions.ConnectionError:
        logger.warning("Redis unavailable - skipping cache write.")


def get_cache_stats():
    """Return basic cache stats - useful for an interview demo or a /cache-stats endpoint."""
    try:
        client = get_client()
        info = client.info("stats")
        keys = client.dbsize()
        return {
            "total_keys_cached": keys,
            "keyspace_hits": info.get("keyspace_hits", 0),
            "keyspace_misses": info.get("keyspace_misses", 0),
        }
    except redis.exceptions.ConnectionError:
        return {"error": "Redis unavailable"}
