"""
app.py
FileChatter - Step 3: Upload a document, extract text, chunk it,
build embeddings, retrieve relevant chunks, and generate a real answer (RAG).
Run with: streamlit run app.py
"""

import streamlit as st
from extract import extract_text
from vector_store import chunk_text, VectorStore
from rag import generate_answer

st.set_page_config(page_title="FileChatter", page_icon="📄")

st.title("📄 FileChatter")
st.caption("Step 3: Ask questions and get real answers from your document (RAG)")

# Keep the vector store in session state so it persists across reruns
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None

uploaded_file = st.file_uploader(
    "Upload a PDF, DOCX, or TXT file",
    type=["pdf", "docx", "txt"]
)

if uploaded_file is not None:
    with st.spinner("Extracting text..."):
        try:
            text = extract_text(uploaded_file)
            st.success(f"Extracted {len(text)} characters from {uploaded_file.name}")
        except Exception as e:
            st.error(f"Error extracting text: {e}")
            text = None

    if text:
        if st.button("Build searchable index"):
            with st.spinner("Chunking text and creating embeddings... this may take a moment"):
                chunks = chunk_text(text)
                store = VectorStore()
                store.build(chunks)
                st.session_state.vector_store = store
                st.session_state.chunks = chunks
            st.success(f"Index built with {len(chunks)} chunks. You can now search below.")

# Search section - only shows once an index has been built
if st.session_state.vector_store is not None:
    st.divider()
    st.subheader("💬 Ask a question about the document")
    query = st.text_input("Your question:")

    if query:
        with st.spinner("Retrieving relevant context..."):
            results = st.session_state.vector_store.search(query, top_k=3)

        with st.spinner("Generating answer..."):
            answer = generate_answer(query, results)

        st.markdown("**Answer:**")
        st.write(answer)

        with st.expander("View source chunks used for this answer"):
            for i, chunk in enumerate(results, 1):
                st.markdown(f"**Chunk {i}:**")
                st.write(chunk)
                st.divider()
else:
    st.info("Upload a file and click 'Build searchable index' to get started.")
