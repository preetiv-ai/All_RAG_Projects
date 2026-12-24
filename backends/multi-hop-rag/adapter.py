"""Multi-Hop RAG: splits a question into steps and searches once per step."""
import json
import urllib.request

import onnxruntime
from tokenizers import Tokenizer

from graphrag import embed
from hub.sdk import PROJECTS, UserError, data_dir, required
from multihop.pipeline import answer_multi_hop, answer_single_hop
from multihop.retriever import Retriever, load_corpus

corpus = load_corpus()
passages = {p.id: p for p in corpus}
demo = json.loads((PROJECTS / "multi-hop-graph-rag/data/multihop/demo.json").read_text(encoding="utf-8"))
recorded = {row["question"].strip().lower(): row for row in demo["rows"]}
retriever = None


class Embedder(embed.Embedder):
    """The project loads its tokenizer through the tokenizers 1.0 API. The other tools here need a version below 1."""

    def __init__(self):
        folder = data_dir("multi-hop-rag")
        for name, path in embed.FILES.items():
            if not (folder / name).exists():
                part = folder / f"{name}.part"
                urllib.request.urlretrieve(embed.BASE + path, part)
                part.replace(folder / name)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])


embed.Embedder = Embedder


class Local:
    """The project's own local class cannot name a model, which Ollama needs."""

    def __init__(self, llm):
        self.llm = llm

    def ask(self, system, user, schema, turns=()):
        messages = [{"role": "system", "content": system}]
        for question, reply in turns:
            messages += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
        return json.loads(self.llm.complete([*messages, {"role": "user", "content": user}], 300, schema))


def show(multi, single, truth=None):
    items = []
    for hop in multi["hops"]:
        proof = passages.get(hop["evidence"])
        items.append({"title": hop["query"], "text": hop["answer"] or "Not found",
                      "meta": (f"From: {proof.title}" if proof else "") + (" (second search)" if hop["retried"] else "")})
    blocks = [{"type": "answer", "label": "Multi-hop answer", "text": multi["answer"] or "The passages do not answer this.",
               "tone": None if multi["answer"] else "warn"},
              {"type": "steps", "title": "One search per step", "items": items},
              {"type": "stats", "items": [
                  {"label": "Ordinary RAG, one search", "value": single["answer"] or "Not found"},
                  *([{"label": "Correct answer", "value": truth}] if truth else [])]}]
    proofs = [passages[h["evidence"]] for h in multi["hops"] if h["evidence"] in passages]
    if proofs:
        blocks.append({"type": "sources", "title": "Passages that prove each step",
                       "items": [{"title": p.title, "text": p.text} for p in dict.fromkeys(proofs)]})
    return blocks


def run(inputs, ctx):
    global retriever
    question = required(inputs, "question", "Type a question first.")
    known = recorded.get(question.lower())
    if ctx.writer == "none":
        if not known:
            raise UserError("Splitting a new question into steps needs a language model. Choose one under \"Answers written by\", or pick an example to replay a saved run.")
        return [{"type": "note", "text": "This is a saved run by a small local model (Qwen3 4B), not a new one."},
                *show(known["runs"]["multi"], known["runs"]["single"], ", ".join(known["answers"]))]
    if retriever is None:
        ctx.status("Loading the search model")
        retriever = Retriever(corpus)
    if ctx.writer == "claude":
        from multihop.llm import Claude
        llm = Claude()
    else:
        llm = Local(ctx.local_llm())
    ctx.status("Splitting the question into steps")
    try:
        multi = answer_multi_hop(question, retriever, llm,
                                 on_hop=lambda n, total, hop: ctx.status(f"Step {n} of {total}: {hop.answer or 'not found'}"))
        ctx.status("Asking ordinary RAG for comparison")
        single = answer_single_hop(question, retriever, llm)
    except (json.JSONDecodeError, KeyError) as error:
        raise UserError("The model did not follow the required format. A larger model usually does.") from error
    return show(multi.to_dict(), single.to_dict(), ", ".join(known["answers"]) if known else None)
