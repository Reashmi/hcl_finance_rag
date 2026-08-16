"""
app.py — Streamlit interface for the Financial Results RAG assistant.

Run with:
    streamlit run app.py
"""

import os
import streamlit as st

from ingest import ingest_files, save_uploaded_file, get_stats, IngestError
from rag import ask, RagError, DEFAULT_TOP_K

st.set_page_config(page_title="Financial Results RAG Assistant", page_icon="📊", layout="wide")

st.title("📊 Financial Results RAG Assistant")
st.caption(
    "Upload quarterly results PDFs, index them, and ask questions in plain English. "
    "Every answer is grounded in the documents you upload and cites the source page."
)

# ---------------------------------------------------------------------------
# Sidebar: collection stats
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Collection status")
    try:
        stats = get_stats()
        st.metric("Chunks stored", stats["total_chunks"])
        st.write(f"**Embedding model:** {stats['embedding_model']}")
        st.write(f"**LLM model:** {stats['llm_model']}")
        st.write(f"**Chunk size / overlap:** {stats['chunk_size']} / {stats['chunk_overlap']}")
        st.write(f"**Collection:** {stats['collection_name']}")
    except IngestError as e:
        st.warning(f"Could not read collection stats yet: {e}")

    st.divider()
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Add it to your .env file.")

# ---------------------------------------------------------------------------
# Step 1: Upload + Index
# ---------------------------------------------------------------------------
st.subheader("1. Upload & index PDFs")

uploaded_files = st.file_uploader(
    "Upload one or more quarterly results PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

col1, col2 = st.columns([1, 3])
with col1:
    index_clicked = st.button("Index documents", type="primary", disabled=not uploaded_files)

if index_clicked:
    with st.spinner("Reading, chunking, embedding, and storing..."):
        try:
            saved_paths = [save_uploaded_file(f, data_dir="./data") for f in uploaded_files]
            result = ingest_files(saved_paths)
            st.success(
                f"{result['files']} file(s) processed, {result['chunks']} chunks stored."
            )
            if result["skipped"]:
                st.warning(f"Some files were skipped: {result['skipped']}")
        except IngestError as e:
            st.error(f"Indexing failed: {e}")

st.divider()

# ---------------------------------------------------------------------------
# Step 2: Ask
# ---------------------------------------------------------------------------
st.subheader("2. Ask a question")

top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=2, max_value=10, value=DEFAULT_TOP_K)

question = st.text_input(
    "Your question",
    placeholder="e.g. What was total revenue in the most recent quarter?",
)
ask_clicked = st.button("Ask", type="primary", disabled=not question)

if ask_clicked:
    with st.spinner("Retrieving relevant chunks and asking GPT-4o..."):
        try:
            result = ask(question, top_k=top_k)
        except RagError as e:
            st.error(str(e))
        else:
            st.markdown("### Answer")
            if result.is_unavailable:
                st.info(result.answer)
            else:
                st.write(result.answer)

            if result.sources:
                st.markdown("### Sources")
                for s in result.sources:
                    with st.expander(f"📄 {s.file} — page {s.page}"):
                        st.write(s.snippet)
            elif not result.is_unavailable:
                st.caption("No sources were returned for this answer.")

st.divider()
st.caption(
    "Answers are generated only from the documents you index above. "
    "If the answer isn't in the uploaded PDFs, the app will say so instead of guessing."
)
