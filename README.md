# 🔍 Docs RAG

Chat with any documentation site. Give it a URL, it crawls and indexes the content, then you can ask questions and get cited answers.

## Stack
- **Crawler**: `requests` + `beautifulsoup4` (static), `playwright` (JS-rendered fallback)
- **Embeddings**: `sentence-transformers` (all-MiniLM-L6-v2)
- **Vector store**: `faiss-cpu`
- **LLM**: Groq (llama-3.1-8b-instant)
- **UI**: Streamlit

---

## Setup

```bash
# 1. Create virtual env
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Playwright browser (for JS-rendered sites)
playwright install chromium

# 4. Set Groq API key (get one free at console.groq.com)
$env:GROQ_API_KEY="gsk_..."   # PowerShell
# set GROQ_API_KEY=gsk_...    # Command Prompt
```

---

## Usage

### Streamlit UI
```bash
streamlit run app.py
```

Use the **"Crawl a site"** tab to auto-crawl an entire docs site, or **"Paste URLs"** to index specific pages manually.

### CLI
```bash
# Crawl a whole site
python main.py crawl https://fastapi.tiangolo.com/

# Index specific pages
python main.py add https://docs.example.com/intro https://docs.example.com/api

# Ask questions (interactive)
python main.py ask

# One-shot question
python main.py ask "how do I add middleware in FastAPI?"

# See what's indexed
python main.py sources
```

---

## Project Structure

```
docs-rag/
├── app.py              # Streamlit UI
├── main.py             # CLI
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── rag.py          # Core pipeline
│   ├── crawler.py      # Web crawling & HTML parsing
│   └── chunker.py      # Text chunking
└── data/
    └── index/          # Persisted FAISS index + chunks.json
```

---

## Good sites to try

| Site | URL |
|---|---|
| FastAPI | https://fastapi.tiangolo.com/ |
| Streamlit | https://docs.streamlit.io/ |
| Pydantic | https://docs.pydantic.dev/latest/ |
| Tailwind CSS | https://tailwindcss.com/docs/ |

---

## How the crawler works

1. Fetches the start URL with `requests` (fast)
2. If the page returns very little text, falls back to `playwright` (handles JS-rendered sites)
3. Strips nav/footer/scripts, targets the main content area using common CSS selectors
4. Extracts all same-domain links and queues them for crawling
5. Stays within the same URL path prefix to avoid crawling unrelated pages

## Week 2 upgrade ideas
- [ ] Respect `robots.txt`
- [ ] Sitemap.xml parsing for smarter URL discovery
- [ ] Hybrid search: BM25 + FAISS (better for code snippets and exact terms)
- [ ] Re-crawl changed pages (store `last_crawled` timestamp per URL)
- [ ] Deduplicate near-identical pages before indexing
