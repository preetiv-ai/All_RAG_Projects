"""Split page sections into passages small enough to rank and cite."""
MAX_WORDS = 170


def chunk_page(page):
    out = []
    for s in page["sections"]:
        start, buf, n = len(out), [], 0
        for line in s["text"].split("\n"):
            w = len(line.split())
            if buf and n + w > MAX_WORDS:
                out.append((s["heading"], "\n".join(buf)))
                buf, n = [], 0
            buf.append(line)
            n += w
        if buf:
            out.append((s["heading"], "\n".join(buf)))
        for i in range(start + 1, len(out)):
            out[i] = (out[i][0] + " (continued)", out[i][1])
    return [
        {"url": page["url"], "title": page["title"], "fetched": page["fetched"], "heading": h, "text": t}
        for h, t in out
        if len(t.split()) >= 6
    ]


def chunk_pages(pages):
    seen, chunks = set(), []
    for p in pages:
        for c in chunk_page(p):
            key = c["text"].lower()  # boilerplate repeated across pages is kept once
            if key not in seen:
                seen.add(key)
                chunks.append({"id": len(chunks), **c})
    return chunks


def search_text(c):
    """What both retrievers see: the passage with its page title and heading."""
    return f"{c['title']}. {c['heading']}\n{c['text']}"
