"""
transcribe.py
Handles audio/video transcription using Assembly AI.
The resulting text is fed into the same chunking + embedding + RAG
pipeline as documents, so audio/video files become queryable too.
"""

import os
import logging
from dotenv import load_dotenv
import assemblyai as aai

load_dotenv()
aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY")

logger = logging.getLogger("filechatter")

# Assembly AI natively accepts these formats - it extracts the audio
# track automatically from video files, no separate conversion needed.
SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".mp4", ".mov", ".webm"}


def is_audio_or_video(filename: str) -> bool:
    """Check if a filename has an audio/video extension we support."""
    ext = os.path.splitext(filename.lower())[1]
    return ext in SUPPORTED_EXTENSIONS


def transcribe_audio(file_path: str) -> str:
    """
    Transcribe a local audio or video file into text using Assembly AI.
    Raises RuntimeError if transcription fails.
    """
    logger.info(f"Starting transcription: {file_path}")

    transcriber = aai.Transcriber()
    transcript = transcriber.transcribe(file_path)

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(f"Transcription failed: {transcript.error}")

    logger.info(f"Transcription complete: {len(transcript.text or '')} characters")
    return transcript.text or ""
