"""Chat with one domain and see each follow-up rewritten before the search.

  python ask.py --domain govt
  python ask.py --domain cloud --backend claude --no-rewrite
"""
import argparse

from qrag.data import DOMAINS
from qrag.llm import get_llm
from qrag.retrieve import METHODS, Retriever
from qrag.rewrite import rewrite

ANSWER = """Answer the question using only the numbered passages.
Cite each passage you use, like [2]. If the passages do not contain the answer, say you could not find it.
Keep the answer under 120 words."""


def ask(llm, retriever, history, question, method="hybrid", use_rewrite=True, k=5):
    query = rewrite(llm, history, question) if use_rewrite else question
    ranked = retriever.search([query])[method][0][:k]
    passages = [retriever.passages[i] for i in ranked]
    context = "\n\n".join(f"[{i}] {p['title']}\n{p['text'].strip()[:1500]}" for i, p in enumerate(passages, 1))
    answer = llm.chat(ANSWER, f"Passages:\n{context}\n\nQuestion: {query}")
    return query, passages, answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=list(DOMAINS), default="govt")
    p.add_argument("--backend", choices=["local", "claude"], default="local")
    p.add_argument("--model")
    p.add_argument("--method", choices=METHODS, default="hybrid")
    p.add_argument("--no-rewrite", action="store_true", help="search with the message as typed")
    a = p.parse_args()
    llm = get_llm(a.backend, a.model)
    print(f"Loading {DOMAINS[a.domain]} (the first run downloads and indexes it)...")
    retriever, history = Retriever(a.domain), []
    print("Ask a question, then a follow-up. Press Enter on an empty line to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if not question:
            break
        query, passages, answer = ask(llm, retriever, history, question, a.method, not a.no_rewrite)
        print(f"\nSearched for: {query}\n\n{answer}\n")
        for i, p in enumerate(passages, 1):
            print(f"  [{i}] {' '.join((p['title'] or p['text']).split())[:70]}  {p['url']}")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
