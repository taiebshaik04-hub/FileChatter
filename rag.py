"""
rag.py
Takes retrieved chunks + a user question, builds a prompt,
and generates a real answer using Gemini (the "generation" half of RAG).
"""

import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

GENERATION_MODEL = "models/gemini-2.5-flash"


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    """Construct a prompt that grounds the model's answer in the retrieved chunks.
    context_chunks: list of {"id": ..., "content": ...} dicts.
    """
    context_text = "\n\n---\n\n".join(c["content"] for c in context_chunks)

    prompt = f"""You are a helpful assistant answering questions based ONLY on the provided context from a document.

Context from the document:
{context_text}

Question: {question}

Instructions:
- Answer the question using only the information in the context above.
- If the context doesn't contain enough information to answer, say so clearly instead of guessing.
- Be concise and direct.

Answer:"""
    return prompt


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """Generate a grounded answer using Gemini, given retrieved context chunks.
    context_chunks: list of {"id": ..., "content": ...} dicts.
    """
    if not context_chunks:
        return "I couldn't find any relevant information in the document to answer this."

    prompt = build_prompt(question, context_chunks)
    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)
    return response.text.strip()


def generate_summary(full_text: str) -> str:
    """Generate a summary of the entire document (used for the 'summary' feature later)."""
    model = genai.GenerativeModel(GENERATION_MODEL)
    prompt = f"Summarize the following document concisely, covering the key points:\n\n{full_text[:30000]}"
    response = model.generate_content(prompt)
    return response.text.strip()


def generate_faqs(full_text: str, num_questions: int = 5) -> str:
    """Generate FAQs from the document (used for the 'FAQ' feature later)."""
    model = genai.GenerativeModel(GENERATION_MODEL)
    prompt = (
        f"Based on the following document, generate {num_questions} frequently asked "
        f"questions (FAQs) with clear, concise answers. Format as Q: ... A: ...\n\n"
        f"{full_text[:30000]}"
    )
    response = model.generate_content(prompt)
    return response.text.strip()
