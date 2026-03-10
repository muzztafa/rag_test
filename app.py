"""
Streamlit UI for Docs RAG
Run with: streamlit run app.py
"""

import streamlit as st
from src import DocsRAG

st.set_page_config(page_title="Docs RAG", page_icon="🔍", layout="wide")
st.title("🔍 Docs RAG")
st.caption("Index any documentation site, then ask questions about it.")

# ── Session state ─────────────────────────────────────────────────────────────

@st.cache_resource
def get_rag() -> DocsRAG:
    rag = DocsRAG()
    try:
        rag.load()
    except FileNotFoundError:
        pass
    return rag

rag = get_rag()

# ── Sidebar: indexing ─────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📥 Index Documentation")

    tab_crawl, tab_urls = st.tabs(["🕷 Crawl a site", "📋 Paste URLs"])

    with tab_crawl:
        st.caption("Give a starting URL — the crawler will follow links and index the whole site.")
        crawl_url  = st.text_input("Start URL", placeholder="https://docs.example.com/")
        max_pages  = st.slider("Max pages", 5, 200, 50)
        if st.button("Crawl & Index", type="primary", key="crawl_btn"):
            if crawl_url:
                with st.spinner(f"Crawling {crawl_url}..."):
                    n = rag.crawl_and_index(crawl_url, max_pages=max_pages)
                st.success(f"✓ Indexed {n} chunks from crawl!")
                st.rerun()

    with tab_urls:
        st.caption("Paste one URL per line to index specific pages only.")
        url_text = st.text_area("URLs (one per line)", height=150,
                                placeholder="https://docs.example.com/intro\nhttps://docs.example.com/api")
        if st.button("Index URLs", type="primary", key="urls_btn"):
            urls = [u.strip() for u in url_text.strip().splitlines() if u.strip()]
            if urls:
                with st.spinner(f"Fetching {len(urls)} URL(s)..."):
                    n = rag.add_urls(urls)
                st.success(f"✓ Indexed {n} chunks from {len(urls)} URL(s)!")
                st.rerun()

    st.divider()
    st.metric("Chunks indexed", len(rag.chunks))
    st.metric("Pages indexed", len(rag.indexed_sources))

    if rag.indexed_sources:
        with st.expander("📄 Indexed pages"):
            for url in rag.indexed_sources:
                st.caption(url)

    if st.button("🗑 Clear index"):
        import shutil
        rag.chunks = []
        rag.index  = None
        shutil.rmtree("data/index", ignore_errors=True)
        st.rerun()

# ── Main: Q&A ─────────────────────────────────────────────────────────────────

if not rag.chunks:
    st.info("👈 Index some documentation using the sidebar to get started.")

    st.subheader("💡 Try these docs sites")
    examples = [
        "https://fastapi.tiangolo.com/",
        "https://docs.streamlit.io/",
        "https://python.langchain.com/docs/introduction/",
        "https://docs.pydantic.dev/latest/",
    ]
    for url in examples:
        st.code(url, language=None)
    st.stop()

# Chat
if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask anything about the indexed docs...")

if question:
    with st.spinner("Searching docs and generating answer..."):
        result = rag.ask(question)
    st.session_state.history.append(result)

for entry in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(entry["question"])

    with st.chat_message("assistant"):
        st.write(entry["answer"])

        with st.expander(f"📎 {len(entry['sources'])} source chunks"):
            for i, src in enumerate(entry["sources"], 1):
                st.markdown(f"**[{i}]** [{src['title'] or src['url']}]({src['url']})")
                st.caption(src["text"][:300] + "...")
                st.divider()
