"""
CLI for Docs RAG

Usage:
  python main.py crawl https://docs.example.com/     # crawl whole site
  python main.py add https://example.com/page1 https://example.com/page2
  python main.py ask "how do I install X?"
  python main.py ask                                  # interactive mode
  python main.py sources                              # list indexed pages
"""

import sys
from src import DocsRAG


def main():
    rag = DocsRAG()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "crawl":
        url = sys.argv[2] if len(sys.argv) > 2 else None
        if not url:
            print("Usage: python main.py crawl <start_url>")
            sys.exit(1)
        rag.crawl_and_index(url)

    elif cmd == "add":
        urls = sys.argv[2:]
        if not urls:
            print("Usage: python main.py add <url1> <url2> ...")
            sys.exit(1)
        rag.add_urls(urls)

    elif cmd == "ask":
        try:
            rag.load()
        except FileNotFoundError:
            print("No index found. Run: python main.py crawl <url>")
            sys.exit(1)

        if len(sys.argv) > 2:
            _ask_and_print(rag, " ".join(sys.argv[2:]))
        else:
            print("Interactive mode — type 'quit' to exit.\n")
            while True:
                q = input("Q: ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if q:
                    _ask_and_print(rag, q)
                    print()

    elif cmd == "sources":
        try:
            rag.load()
            print(f"\nIndexed pages ({len(rag.indexed_sources)}):")
            for url in rag.indexed_sources:
                print(f"  {url}")
        except FileNotFoundError:
            print("No index found.")

    else:
        print(__doc__)


def _ask_and_print(rag: DocsRAG, question: str):
    result = rag.ask(question)
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")
    print(result["answer"])
    print(f"\n--- Sources ---")
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] {src['title'] or src['url']}")
        print(f"       {src['url']}")
    print()


if __name__ == "__main__":
    main()
