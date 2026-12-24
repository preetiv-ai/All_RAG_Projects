"""Extract relations with Claude instead of the verb rules. Costs money: one request per chunk.

    python -m graphrag.llm_extract --limit 50     try 50 chunks first
    python -m graphrag.llm_extract                the whole corpus
    python -m graphrag.graph --claude             rebuild the graph with the result

Finished chunks are saved as they complete, so a stopped run continues where it left off.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .claude import OPTIONS, client
from .entities import DATA, Linker, build_entities, load_corpus
from .extract import RELATIONS

NAMES = [name for name, *_ in RELATIONS]
SYSTEM = (
    "Extract relations between Kubernetes concepts from one passage of documentation. Use only the listed entities, "
    "by id. State a relation only if the passage says it, in the direction source -> relation -> target, and copy the "
    "sentence that says it word for word as evidence. Return an empty list if there are none."
)
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["relations"],
    "properties": {"relations": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["source", "relation", "target", "evidence"],
        "properties": {"source": {"type": "string"}, "relation": {"type": "string", "enum": NAMES},
                       "target": {"type": "string"}, "evidence": {"type": "string"}}}}},
}


def flat(text):
    return " ".join(text.split())


def extract_chunk(chunk, linker, api):
    """Ask for relations, then keep only those with known entities and evidence that is really in the passage."""
    present = sorted({e for _, _, e in linker.find(chunk["text"])})
    if len(present) < 2:
        return []
    listing = "\n".join(f"{e}: {linker.entities[e]['name']}" for e in present)
    response = api.beta.messages.create(
        **OPTIONS, output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}, system=SYSTEM,
        messages=[{"role": "user", "content": f"<entities>\n{listing}\n</entities>\n\n<passage>\n{chunk['text']}\n</passage>"}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"chunk {chunk['id']}: {response.stop_reason}")
    found = json.loads("".join(b.text for b in response.content if b.type == "text"))["relations"]
    return [{**r, "chunk": chunk["id"]} for r in found
            if r["source"] in present and r["target"] in present and r["source"] != r["target"]
            and flat(r["evidence"]) and flat(r["evidence"]) in flat(chunk["text"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    corpus, glossary = load_corpus()
    linker, api = Linker(build_entities(corpus["chunks"], glossary)), client()
    log = DATA / "llm_triples.jsonl"
    done = {json.loads(line)["chunk"] for line in log.read_text(encoding="utf-8").splitlines()} if log.exists() else set()
    todo = [c for c in corpus["chunks"][:args.limit] if c["id"] not in done]

    def run(chunk):
        try:
            return chunk["id"], extract_chunk(chunk, linker, api), None
        except Exception as error:  # keep going: a failed chunk is retried on the next run
            return chunk["id"], [], error

    failed = 0
    with ThreadPoolExecutor(4) as pool, log.open("a", encoding="utf-8") as out:
        for cid, triples, error in pool.map(run, todo):
            if error:
                failed += 1
                print(f"chunk {cid} failed: {error}")
                continue
            out.write(json.dumps({"chunk": cid, "triples": triples}, ensure_ascii=False) + "\n")
            out.flush()
    triples = [t for line in log.read_text(encoding="utf-8").splitlines() for t in json.loads(line)["triples"]]
    (DATA / "llm_triples.json").write_text(json.dumps(triples, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(triples)} relations from {len(todo) - failed} new chunks, {failed} failed")


if __name__ == "__main__":
    main()
