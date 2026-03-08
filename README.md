# 📚 Paper RAG

A progressive RAG project for learning retrieval-augmented generation — starting
simple and adding complexity week by week.

## Stack
- **Embeddings**: `sentence-transformers` (all-MiniLM-L6-v2)
- **Vector store**: `faiss-cpu` (local, no server needed)
- **LLM**: Claude via `anthropic` SDK
- **PDF parsing**: `pymupdf`
- **UI**: `streamlit`

---

## Setup

```bash
# 1. Clone / enter the project
cd paper-rag

# 2. Create a virtual env
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install deps
pip install -r requirements.txt

# 4. Set your Anthropic API key
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Usage

### Option A — Streamlit UI (recommended)
```bash
streamlit run app.py
```
Then open http://localhost:8501, upload PDFs via the sidebar, and ask questions.

### Option B — CLI
```bash
# Drop PDFs into data/papers/ then:
python main.py index

# Ask questions
python main.py ask "What methods do these papers use for evaluation?"
python main.py ask   # interactive mode
```

---

## Project Structure

```
paper-rag/
├── app.py              # Streamlit UI
├── main.py             # CLI entry point
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── rag.py          # Core pipeline (index, retrieve, generate)
│   ├── parser.py       # PDF → (page, text) extraction
│   └── chunker.py      # Text → overlapping chunks
└── data/
    ├── papers/         # Drop your PDFs here
    └── index/          # Auto-generated FAISS index + chunks.json
```

---

## Learning Roadmap

### ✅ Week 1 — Naive RAG (this branch)
- [x] PDF parsing with pymupdf
- [x] Fixed-size chunking with overlap
- [x] Dense retrieval with FAISS (L2 distance)
- [x] Prompt engineering for citation-aware answers
- [x] Persistent index (save/load)

### 🔜 Week 2 — Better Retrieval
- [ ] **Semantic chunking** — split on embedding similarity drops instead of fixed size
- [ ] **Hybrid search** — combine FAISS (semantic) + BM25 (keyword) with RRF fusion
- [ ] **Metadata filtering** — filter by paper/author/year before semantic search
- [ ] **Re-ranking** — use a cross-encoder to re-score top-k results

### 🔜 Week 3 — Advanced Techniques
- [ ] **HyDE** — generate a hypothetical answer, embed it, use that for retrieval
- [ ] **Multi-query** — generate N query variants, retrieve for each, merge results
- [ ] **Parent-child chunking** — retrieve small chunks, return larger context window
- [ ] **ChromaDB** — swap out FAISS for a proper vector DB with metadata support

### 🔜 Week 4 — Polish
- [ ] Streaming responses
- [ ] Conversation history (multi-turn)
- [ ] Evaluation with RAGAS (faithfulness, answer relevancy, context precision)

---

## Key Concepts to Understand

**Why chunking matters**: LLMs have limited context windows. We split docs into
chunks so we only send the *relevant* parts to the model, not the whole paper.

**Why overlap?**: Overlap between chunks prevents answers from being split across
chunk boundaries. If a key sentence lands at the end of chunk N, it also appears
at the start of chunk N+1.

**L2 vs cosine distance**: FAISS `IndexFlatL2` uses Euclidean distance. For
normalized embeddings (sentence-transformers normalizes by default), L2 and
cosine similarity produce equivalent rankings.

**Top-k tradeoff**: Higher k = more context = potentially better answer, but also
more noise and higher token cost. k=5 is a good default; experiment!
