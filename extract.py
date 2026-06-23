"""
extract.py
Handles extracting raw text from uploaded files (PDF, DOCX, TXT).
"""

import pypdf
import docx


def extract_text_from_pdf(file) -> str:
    """Extract text from a PDF file object."""
    reader = pypdf.PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def extract_text_from_docx(file) -> str:
    """Extract text from a DOCX file object."""
    document = docx.Document(file)
    text = "\n".join(para.text for para in document.paragraphs if para.text.strip())
    return text.strip()


def extract_text_from_txt(file) -> str:
    """Extract text from a TXT file object."""
    text = file.read()
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="ignore")
    return text.strip()


def extract_text(uploaded_file) -> str:
    """
    Main dispatcher: takes a Streamlit UploadedFile object,
    detects its type by extension, and returns extracted text.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    elif filename.endswith(".txt"):
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")
