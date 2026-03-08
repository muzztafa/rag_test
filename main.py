"""
CLI for Paper RAG — useful for quick testing without the UI.

Usage:
  python main.py index              # index all PDFs in data/papers/
  python main.py ask "your question"
  python main.py ask                # interactive mode
"""

import sys
from src import PaperRAG


def main():
    rag = PaperRAG()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "index":
        rag.index_folder("data/papers")

    elif cmd == "ask":
        # Try to load existing index
        try:
            rag.load()
        except FileNotFoundError:
            print("No index found. Run: python main.py index")
            sys.exit(1)

        # One-shot or interactive
        if len(sys.argv) > 2:
            question = " ".join(sys.argv[2:])
            _ask_and_print(rag, question)
        else:
            print("Interactive mode — type 'quit' to exit.\n")
            while True:
                question = input("Q: ").strip()
                if question.lower() in ("quit", "exit", "q"):
                    break
                if question:
                    _ask_and_print(rag, question)
                    print()

    else:
        print(__doc__)


def _ask_and_print(rag: PaperRAG, question: str):
    result = rag.ask(question)
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")
    print(result["answer"])
    print(f"\n--- Sources ---")
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] {src['source']} p.{src['page']}  (score={src['score']:.3f})")
    print()


if __name__ == "__main__":
    main()
