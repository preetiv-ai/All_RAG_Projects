"""Build the text an LLM reads, for both arms, inside the same character budget."""
from .index import flat, row_text

BUDGET = 3600

PROMPT = """Answer the question using only the context. Reply with the value or name only, no explanation. \
If the context does not contain the answer, reply "not found".

Context:
{context}

Question: {question}"""


def plain_context(chunks, ranked, budget=BUDGET):
    out, used = [], 0
    for i in ranked:
        c = chunks[i]
        if used + len(c["text"]) > budget and out:
            break
        out.append(f"[{c['doc']} page {c['page']}]\n{c['text']}")
        used += len(c["text"])
    return "\n\n".join(out)


def table_context(ix, ranked, budget=BUDGET):
    """Whole table when it is small, otherwise the rows that matched. Every row repeats its headers."""
    hits, order = {}, []
    for i in ranked:
        c = ix["chunks"][i]
        key = ("t", c["table"]) if "table" in c else ("p", i)
        if key not in hits:
            hits[key] = []
            order.append(key)
        if "table" in c:
            hits[key].append(c["row"])
    out, used = [], 0
    for kind, k in order:
        room = budget - used
        if room < 300:
            break
        if kind == "p":
            c = ix["chunks"][k]
            block = f"[{c['doc']} page {c['page']}]\n{c['text']}"
        else:
            t = ix["tables"][k]
            head = f"[{t['doc']} page {t['page']}] Table: {t['caption']} (first column: {flat(t['headers'][0]) or 'label'})"
            rows = [row_text(t, r) for r in t["rows"]]
            if len(head) + sum(map(len, rows)) + len(rows) > min(room, 0.75 * budget):
                keep, size = [], len(head)
                for r in hits[kind, k]:
                    if size + len(rows[r]) + 1 > min(room, 0.75 * budget):
                        break
                    keep.append(r)
                    size += len(rows[r]) + 1
                rows = [rows[r] for r in sorted(keep)]
            if not rows:
                continue
            block = "\n".join([head, *rows])
        if len(block) > room and out:
            continue
        out.append(block)
        used += len(block)
    return "\n\n".join(out)
