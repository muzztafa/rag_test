"""
Crawler — fetches docs pages and optionally crawls a whole site.

Strategy:
  - Uses `requests` + `beautifulsoup4` for static sites (fast)
  - Falls back to `playwright` for JS-rendered sites (slower but thorough)
  - Auto-detects JS rendering need based on empty content from requests
  - Stays within the same domain/path prefix to avoid crawling the internet
"""

import time
import re
from urllib.parse import urljoin, urlparse
from collections import deque

import requests
from bs4 import BeautifulSoup

# ── Config ────────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": "Mozilla/5.0 (docs-rag-bot; educational project)"
}
REQUEST_DELAY  = 0.5   # seconds between requests (be polite)
MAX_PAGES      = 200   # hard cap when auto-crawling


# ── Main entry points ─────────────────────────────────────────────────────────

def fetch_url(url: str) -> dict:
    """
    Fetch a single URL. Returns:
      {"url": ..., "title": ..., "text": ..., "links": [...]}
    """
    html = _get_html(url)
    if not html:
        return {"url": url, "title": "", "text": "", "links": []}
    return _parse_html(url, html)


def crawl_site(start_url: str, max_pages: int = MAX_PAGES) -> list[dict]:
    """
    Crawl a docs site starting from start_url.
    Stays within the same domain + path prefix.
    Returns list of page dicts: {"url", "title", "text", "links"}
    """
    base        = _base_prefix(start_url)
    visited     = set()
    queue       = deque([start_url])
    pages       = []

    print(f"  Crawling: {base}  (max {max_pages} pages)")

    while queue and len(pages) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        print(f"  [{len(pages)+1}] {url}")
        page = fetch_url(url)

        if page["text"]:
            pages.append(page)

        # Enqueue links that stay within the base prefix
        for link in page.get("links", []):
            if link not in visited and link.startswith(base):
                queue.append(link)

        time.sleep(REQUEST_DELAY)

    print(f"  ✓ Crawled {len(pages)} pages")
    return pages


# ── HTML fetching ─────────────────────────────────────────────────────────────

def _get_html(url: str) -> str | None:
    """Try requests first; fall back to playwright if content looks JS-rendered."""
    html = _fetch_with_requests(url)

    # Heuristic: if we got HTML but very little visible text, try playwright
    if html:
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        if len(text) > 200:
            return html   # static HTML, good enough

    # Try playwright for JS-rendered pages
    try:
        return _fetch_with_playwright(url)
    except Exception as e:
        print(f"    ⚠ playwright failed ({e}), using requests result")
        return html


def _fetch_with_requests(url: str) -> str | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        print(f"    ✗ requests failed: {e}")
        return None


def _fetch_with_playwright(url: str) -> str | None:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page    = browser.new_page()
            page.goto(url, wait_until="networkidle", timeout=20000)
            html    = page.content()
            browser.close()
            return html
    except ImportError:
        raise Exception("playwright not installed — run: pip install playwright && playwright install chromium")


# ── HTML parsing ──────────────────────────────────────────────────────────────

# Tags to strip entirely (scripts, styles, nav clutter)
_STRIP_TAGS = ["script", "style", "nav", "footer", "header",
               "aside", "form", "noscript", "svg", "img"]

# CSS selectors for the main content area (tries each in order)
_CONTENT_SELECTORS = [
    "article", "main", "[role='main']",
    ".content", ".documentation", ".docs-content",
    "#content", "#main", "#docs",
    ".markdown-body",   # GitHub
    ".rst-content",     # ReadTheDocs
    ".md-content",      # MkDocs Material
]


def _parse_html(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    # Title
    title = ""
    if soup.title:
        title = soup.title.string or ""
    if not title and (h1 := soup.find("h1")):
        title = h1.get_text(strip=True)

    # Extract main content
    content = None
    for selector in _CONTENT_SELECTORS:
        content = soup.select_one(selector)
        if content:
            break
    if not content:
        content = soup.find("body") or soup

    # Strip noise tags
    for tag in content.find_all(_STRIP_TAGS):
        tag.decompose()

    # Clean text
    text = content.get_text(separator="\n", strip=True)
    text = _clean_text(text)

    # Extract same-domain links
    links = []
    base_domain = urlparse(url).netloc
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].split("?")[0]  # strip fragments & params
        if not href:
            continue
        abs_url = urljoin(url, href)
        if urlparse(abs_url).netloc == base_domain and abs_url.startswith("http"):
            links.append(abs_url)

    return {"url": url, "title": title.strip(), "text": text, "links": list(set(links))}


def _clean_text(text: str) -> str:
    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _base_prefix(url: str) -> str:
    """
    Returns the base prefix to stay within during crawling.
    e.g. https://docs.example.com/guide/intro → https://docs.example.com/guide/
    """
    parsed = urlparse(url)
    path   = parsed.path
    # Keep everything up to the last '/'
    prefix_path = path.rsplit("/", 1)[0] + "/"
    return f"{parsed.scheme}://{parsed.netloc}{prefix_path}"
