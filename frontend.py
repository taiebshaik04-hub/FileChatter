"""
frontend.py
FileChatter - Streamlit frontend.

This is a UI layer that calls the FastAPI backend (main.py) over HTTP.
It does NOT contain any RAG/AI logic itself - that all lives in the backend.

Run with: streamlit run frontend.py
(Make sure `uvicorn main:app --reload` is also running in another terminal)
"""

import streamlit as st
import requests

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="FileChatter", page_icon="📄", layout="wide")

st.title("📄 FileChatter")
st.caption("RAG-powered document Q&A — upload a file, then ask questions, get summaries, or generate FAQs.")

# --- Session state setup ---
if "document_id" not in st.session_state:
    st.session_state.document_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None


def api_get(path):
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=30)
        return resp
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the backend. Is `uvicorn main:app --reload` running?")
        return None


def api_post(path, **kwargs):
    try:
        resp = requests.post(f"{API_BASE}{path}", timeout=120, **kwargs)
        return resp
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the backend. Is `uvicorn main:app --reload` running?")
        return None


# --- Sidebar: backend health + cache stats ---
with st.sidebar:
    st.subheader("Backend status")
    health_resp = api_get("/health")
    if health_resp and health_resp.status_code == 200:
        st.success("API: online")
    else:
        st.error("API: offline")

    cache_resp = api_get("/cache-stats")
    if cache_resp and cache_resp.status_code == 200:
        stats = cache_resp.json()
        st.metric("Cached embeddings", stats.get("total_keys_cached", "-"))
        col1, col2 = st.columns(2)
        col1.metric("Cache hits", stats.get("keyspace_hits", "-"))
        col2.metric("Cache misses", stats.get("keyspace_misses", "-"))

    st.divider()
    if st.session_state.document_id:
        st.subheader("Active document")
        st.write(f"**{st.session_state.filename}**")
        st.write(f"ID: {st.session_state.document_id}")
        if st.button("Clear / upload a new file"):
            st.session_state.document_id = None
            st.session_state.filename = None
            st.rerun()


# --- Main area: upload ---
if not st.session_state.document_id:
    st.subheader("1. Upload a document")
    uploaded_file = st.file_uploader(
        "Choose a PDF, DOCX, TXT, or audio/video file (MP3, WAV, M4A, MP4, MOV)",
        type=["pdf", "docx", "txt", "mp3", "wav", "m4a", "flac", "mp4", "mov", "webm"]
    )

    if uploaded_file is not None:
        if st.button("Process document", type="primary"):
            with st.spinner("Processing... (text extraction is quick; audio/video transcription can take 30-60s)"):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                resp = api_post("/documents/upload", files=files)

            if resp is None:
                pass
            elif resp.status_code == 200:
                data = resp.json()
                st.session_state.document_id = data["document_id"]
                st.session_state.filename = data["filename"]
                st.success(
                    f"Processed in {data['processing_time_ms']}ms — "
                    f"{data['chunk_count']} chunks from {data['char_count']} characters."
                )
                st.rerun()
            else:
                st.error(f"Upload failed: {resp.json().get('detail', resp.text)}")

else:
    # --- Main area: ask / summary / faqs tabs ---
    tab_ask, tab_summary, tab_faqs, tab_history = st.tabs(["💬 Ask", "📝 Summary", "❓ FAQs", "📊 History"])

    with tab_ask:
        st.subheader("Ask a question about this document")
        question = st.text_input("Your question:", key="ask_input")
        top_k = st.slider("Number of chunks to retrieve", 1, 5, 3)

        if st.button("Ask", type="primary") and question:
            with st.spinner("Retrieving context and generating answer..."):
                resp = api_post(
                    f"/documents/{st.session_state.document_id}/ask",
                    json={"question": question, "top_k": top_k}
                )
            if resp is None:
                pass
            elif resp.status_code == 200:
                data = resp.json()
                st.markdown("**Answer:**")
                st.write(data["answer"])
                st.caption(f"Latency: {data['latency_ms']}ms · Chunks used: {data['retrieved_chunk_ids']}")
            else:
                st.error(f"Error: {resp.json().get('detail', resp.text)}")

    with tab_summary:
        st.subheader("Generate a summary of the full document")
        if st.button("Generate summary", type="primary"):
            with st.spinner("Reading the full document and summarizing... (10-15s)"):
                resp = api_post(f"/documents/{st.session_state.document_id}/summary")
            if resp is None:
                pass
            elif resp.status_code == 200:
                data = resp.json()
                st.markdown("**Summary:**")
                st.write(data["summary"])
                st.caption(f"Latency: {data['latency_ms']}ms")
            else:
                st.error(f"Error: {resp.json().get('detail', resp.text)}")

    with tab_faqs:
        st.subheader("Generate FAQs from the document")
        num_questions = st.slider("Number of FAQs", 3, 10, 5)
        if st.button("Generate FAQs", type="primary"):
            with st.spinner("Generating FAQs... (10-15s)"):
                resp = api_post(
                    f"/documents/{st.session_state.document_id}/faqs",
                    json={"num_questions": num_questions}
                )
            if resp is None:
                pass
            elif resp.status_code == 200:
                data = resp.json()
                st.markdown("**FAQs:**")
                st.write(data["faqs"])
                st.caption(f"Latency: {data['latency_ms']}ms")
            else:
                st.error(f"Error: {resp.json().get('detail', resp.text)}")

    with tab_history:
        st.subheader("Query history for this document")
        if st.button("Refresh history"):
            st.rerun()

        resp = api_get(f"/documents/{st.session_state.document_id}/history")
        if resp and resp.status_code == 200:
            history = resp.json()
            if not history:
                st.info("No queries logged yet for this document.")
            for entry in history:
                with st.expander(f"{entry['question'][:60]} — {entry['latency_ms']}ms — {entry['status']}"):
                    st.write("**Question:**", entry["question"])
                    st.write("**Answer:**", entry["answer"])
                    st.caption(f"Chunk IDs: {entry['retrieved_chunk_ids']} · {entry['created_at']}")
