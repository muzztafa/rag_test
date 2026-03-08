"""
Week 1 - Naive RAG Pipeline
Flow: PDF → chunks → embeddings → FAISS index → retrieve → LLM answer
"""

import os
import json
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

from .parser import parse_pdf
from .chunker import chunk_text

# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL = "all-MiniLM-L6-v2"          # fast, good quality, 384-dim
GROQ_MODEL  = "llama-3.1-8b-instant"     # fast & free; swap to "llama-3.3-70b-versatile" for better quality
TOP_K       = 5                           # chunks to retrieve per query
INDEX_PATH  = Path("data/index")          # where we persist the FAISS index

# ── RAG Pipeline ──────────────────────────────────────────────────────────────

class PaperRAG:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder  = SentenceTransformer(EMBED_MODEL)
        self.client    = Groq()   # reads GROQ_API_KEY from env
        self.chunks    : list[dict] = []   # {"text": ..., "source": ..., "page": ...}
        self.index     : Optional[faiss.IndexFlatL2] = None
        INDEX_PATH.mkdir(parents=True, exist_ok=True)

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_paper(self, pdf_path: str) -> int:
        """Parse a PDF, chunk it, embed chunks, add to FAISS index."""
        path   = Path(pdf_path)
        pages  = parse_pdf(path)
        new_chunks = []

        for page_num, text in pages:
            for chunk in chunk_text(text):
                new_chunks.append({
                    "text"   : chunk,
                    "source" : path.name,
                    "page"   : page_num,
                })

        if not new_chunks:
            print(f"  No content extracted from {path.name}")
            return 0

        print(f"  Embedding {len(new_chunks)} chunks from {path.name}...")
        embeddings = self._embed([c["text"] for c in new_chunks])

        # Build or extend FAISS index
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        print(f"  ✓ Indexed {len(new_chunks)} chunks (total: {len(self.chunks)})")
        return len(new_chunks)

    def index_folder(self, folder: str = "data/papers"):
        """Index all PDFs in a folder."""
        pdfs = list(Path(folder).glob("*.pdf"))
        if not pdfs:
            print(f"No PDFs found in {folder}/")
            return
        for pdf in pdfs:
            print(f"\nProcessing: {pdf.name}")
            self.add_paper(str(pdf))
        self.save()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Embed query, search FAISS, return top-k chunks."""
        if self.index is None or len(self.chunks) == 0:
            raise ValueError("Index is empty — run index_folder() first.")

        q_emb = self._embed([query])
        distances, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(dist)
            results.append(chunk)
        return results

    # ── Generation ────────────────────────────────────────────────────────────

    def ask(self, question: str, top_k: int = TOP_K) -> dict:
        """Full RAG: retrieve relevant chunks → build prompt → call Claude."""
        chunks = self.retrieve(question, top_k)

        # Build context block
        context_parts = []
        for i, c in enumerate(chunks, 1):
            context_parts.append(
                f"[{i}] Source: {c['source']} (page {c['page']})\n{c['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""You are a research assistant. Answer the question using ONLY the provided context.
If the context doesn't contain enough information, say so clearly.
Always cite which source(s) you used by referencing [1], [2], etc.

CONTEXT:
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
        print(f"\n✓ Saved index ({len(self.chunks)} chunks) to {INDEX_PATH}/")

    def load(self):
        index_file  = INDEX_PATH / "index.faiss"
        chunks_file = INDEX_PATH / "chunks.json"
        if not index_file.exists():
            raise FileNotFoundError("No saved index found. Run index_folder() first.")
        self.index  = faiss.read_index(str(index_file))
        with open(chunks_file) as f:
            self.chunks = json.load(f)
        print(f"✓ Loaded index ({len(self.chunks)} chunks)")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> np.ndarray:
        embs = self.embedder.encode(texts, show_progress_bar=False)
        return np.array(embs, dtype=np.float32)
