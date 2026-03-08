"""
Streamlit UI for Paper RAG
Run with: streamlit run app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
from src import PaperRAG

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "Paper RAG",
    page_icon  = "📚",
    layout     = "wide",
)

st.title("📚 Research Paper RAG")
st.caption("Upload papers, then ask questions across all of them.")

# ── Session state ─────────────────────────────────────────────────────────────

@st.cache_resource
def get_rag() -> PaperRAG:
    rag = PaperRAG()
    # Auto-load saved index if it exists
    try:
        rag.load()
    except FileNotFoundError:
        pass
    return rag

rag = get_rag()

# ── Sidebar: upload & index ───────────────────────────────────────────────────

with st.sidebar:
    st.header("📄 Add Papers")

    uploaded = st.file_uploader(
        "Upload PDF(s)",
        type    = ["pdf"],
        accept_multiple_files = True,
    )

    if uploaded and st.button("Index Papers", type="primary"):
        progress = st.progress(0)
        for i, f in enumerate(uploaded):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            with st.spinner(f"Indexing {f.name}..."):
                n = rag.add_paper(tmp_path)
            os.unlink(tmp_path)
            progress.progress((i + 1) / len(uploaded))
        rag.save()
        st.success(f"✓ Indexed {len(uploaded)} paper(s)!")

    st.divider()
    st.metric("Chunks indexed", len(rag.chunks))
    sources = list({c["source"] for c in rag.chunks})
    if sources:
        st.caption("**Papers loaded:**")
        for s in sorted(sources):
            st.caption(f"• {s}")

    if st.button("🗑 Clear index"):
        import shutil, faiss, numpy as np
        rag.chunks = []
        rag.index  = None
        shutil.rmtree("data/index", ignore_errors=True)
        st.rerun()

# ── Main: Q&A ─────────────────────────────────────────────────────────────────

if not rag.chunks:
    st.info("👈 Upload and index at least one PDF to get started.")
    st.stop()

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question about your papers...")

if question:
    with st.spinner("Retrieving and generating..."):
        result = rag.ask(question)
    st.session_state.history.append(result)

# Render history (newest first)
for entry in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(entry["question"])

    with st.chat_message("assistant"):
        st.write(entry["answer"])

        with st.expander(f"📎 {len(entry['sources'])} source chunks used"):
            for i, src in enumerate(entry["sources"], 1):
                st.markdown(f"**[{i}] {src['source']}** — page {src['page']} *(score: {src['score']:.2f})*")
                st.caption(src["text"][:300] + "...")
                st.divider()
