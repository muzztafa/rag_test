"""
Docs RAG Pipeline
Flow: URL(s) → crawl/fetch → chunk → embed → FAISS index → retrieve → LLM answer
"""

import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

from .chunker import chunk_text
from .crawler import fetch_url, crawl_site

# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL  = "llama-3.1-8b-instant"   # swap to "llama-3.3-70b-versatile" for better quality
TOP_K       = 5
INDEX_PATH  = Path("data/index")


# ── RAG Pipeline ──────────────────────────────────────────────────────────────

class DocsRAG:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.client   = Groq()
        self.chunks   : list[dict] = []   # {"text", "url", "title"}
        self.index    : Optional[faiss.IndexFlatL2] = None
        INDEX_PATH.mkdir(parents=True, exist_ok=True)

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_url(self, url: str) -> int:
        """Fetch a single URL, chunk it, embed and index."""
        print(f"\nFetching: {url}")
        page = fetch_url(url)
        return self._index_page(page)

    def add_urls(self, urls: list[str]) -> int:
        """Fetch and index a list of URLs."""
        total = 0
        for url in urls:
            total += self.add_url(url)
        self.save()
        return total

    def crawl_and_index(self, start_url: str, max_pages: int = 50) -> int:
        """Crawl a docs site from start_url and index all pages found."""
        print(f"\nCrawling site from: {start_url}")
        pages = crawl_site(start_url, max_pages=max_pages)
        total = 0
        for page in pages:
            total += self._index_page(page)
        self.save()
        print(f"\n✓ Total chunks indexed: {total}")
        return total

    def _index_page(self, page: dict) -> int:
        """Chunk a page dict and add to FAISS index."""
        if not page["text"]:
            return 0

        new_chunks = []
        for chunk in chunk_text(page["text"]):
            new_chunks.append({
                "text"  : chunk,
                "url"   : page["url"],
                "title" : page["title"],
            })

        if not new_chunks:
            return 0

        embeddings = self._embed([c["text"] for c in new_chunks])
        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        return len(new_chunks)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if self.index is None or not self.chunks:
            raise ValueError("Index is empty — add URLs first.")

        q_emb = self._embed([query])
        distances, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            # If persisted FAISS index and chunks list are out of sync, FAISS can
            # return an id that doesn't exist in self.chunks.
            if idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(dist)
            results.append(chunk)
        return results

    # ── Generation ────────────────────────────────────────────────────────────

    def ask(self, question: str, top_k: int = TOP_K) -> dict:
        chunks = self.retrieve(question, top_k)

        context_parts = []
        for i, c in enumerate(chunks, 1):
            context_parts.append(
                f"[{i}] {c['title']} ({c['url']})\n{c['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""You are a documentation assistant. Answer the question using ONLY the provided documentation context.
Be specific and practical. Include code examples from the docs if relevant.
If the context doesn't contain enough information, say so clearly.
Always cite your sources using [1], [2], etc.

DOCUMENTATION CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        response = self.client.chat.completions.create(
            model      = GROQ_MODEL,
            max_tokens = 1024,
            messages   = [{"role": "user", "content": prompt}],
        )

        return {
            "answer"  : response.choices[0].message.content,
            "sources" : chunks,
            "question": question,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        faiss.write_index(self.index, str(INDEX_PATH / "index.faiss"))
        with open(INDEX_PATH / "chunks.json", "w") as f:
            json.dump(self.chunks, f, indent=2)
        print(f"✓ Saved index ({len(self.chunks)} chunks)")

    def load(self):
        index_file  = INDEX_PATH / "index.faiss"
        chunks_file = INDEX_PATH / "chunks.json"
        if not index_file.exists():
            raise FileNotFoundError("No saved index found.")
        self.index  = faiss.read_index(str(index_file))
        with open(chunks_file) as f:
            self.chunks = json.load(f)
        # Sanity check: FAISS ids must match chunk list positions.
        if self.index is not None and self.index.ntotal != len(self.chunks):
            raise ValueError(
                "Saved index is inconsistent (index.faiss and chunks.json have different sizes). "
                "Delete data/index/ and re-index to rebuild a matching index."
            )
        print(f"✓ Loaded index ({len(self.chunks)} chunks)")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> np.ndarray:
        embs = self.embedder.encode(texts, show_progress_bar=False)
        return np.array(embs, dtype=np.float32)

    @property
    def indexed_sources(self) -> list[str]:
        return sorted(set(c["url"] for c in self.chunks))

    @property
    def indexed_titles(self) -> list[str]:
        return sorted(set(c["title"] for c in self.chunks if c["title"]))
