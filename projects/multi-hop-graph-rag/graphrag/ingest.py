"""Turn a checkout of kubernetes/website into clean, heading-aware chunks.

    python -m graphrag.ingest /path/to/website

Writes data/chunks.json and data/glossary.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SECTIONS = ["overview", "architecture", "containers", "workloads", "services-networking", "storage",
            "resource-management", "configuration", "security", "policy", "scheduling-eviction",
            "cluster-administration", "extend-kubernetes", "windows"]
MAX_WORDS, MIN_WORDS = 230, 25

FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
TOOLTIP = re.compile(r"\{\{<\s*glossary_tooltip\s+(.*?)>\}\}", re.S)
ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def front_matter(raw: str) -> tuple[dict, str]:
    """Read the few front-matter keys we need, without a YAML dependency."""
    match = FRONT.match(raw)
    if not match:
        return {}, raw
    head, meta = match.group(1), {}
    for key in ("title", "id", "full_link"):
        m = re.search(rf"^{key}:\s*(.+)$", head, re.M)
        if m:
            meta[key] = m.group(1).strip().strip("\"'")
    aka = re.search(r"^aka:\s*\n((?:\s*-\s*.+\n?)+)", head, re.M)
    meta["aka"] = [a.strip().strip("\"'") for a in re.findall(r"-\s*(.+)", aka.group(1))] if aka else []
    meta["kinds"] = re.findall(r"^\s*-?\s*kind:\s*\"?(\w+)", head, re.M)
    return meta, raw[match.end():]


def clean(body: str, titles: dict[str, str]) -> str:
    def tooltip(m):
        attrs = dict(ATTR.findall(m.group(1)))
        return attrs.get("text") or titles.get(attrs.get("term_id", ""), attrs.get("term_id", ""))

    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", "", body, flags=re.S | re.M)
    body = re.sub(r"\{\{<\s*(mermaid|highlight)\b.*?\{\{<\s*/\s*\1\s*>\}\}", "", body, flags=re.S)
    body = TOOLTIP.sub(tooltip, body)
    body = re.sub(r"\{\{[<%].*?[%>]\}\}", "", body, flags=re.S)
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", body)
    body = re.sub(r"</?[a-zA-Z][^>]*>", "", body)
    body = re.sub(r"(\*\*|__)(.+?)\1", r"\2", body)
    return body


def slug(heading: str) -> str:
    return re.sub(r"[^\w-]", "", heading.lower().replace(" ", "-"))


def split_sections(body: str):
    """Yield (heading path, anchor, text) for each markdown section."""
    path, anchor, buf = [], "", []
    for line in body.splitlines():
        m = re.match(r"^(#{2,6})\s+(.*)$", line)
        if m:
            yield list(path), anchor, "\n".join(buf)
            buf, title = [], m.group(2).strip()
            explicit = re.search(r"\{#([\w-]+)[^}]*\}", title)
            title = re.sub(r"\s*\{.*?\}\s*$", "", title).strip("# `")
            path = path[: len(m.group(1)) - 2] + [title]
            anchor = explicit.group(1) if explicit else slug(title)
        else:
            buf.append(line)
    yield list(path), anchor, "\n".join(buf)


def pack(text: str) -> list[str]:
    """Join paragraphs into passages of at most MAX_WORDS, never splitting a paragraph."""
    paras = [re.sub(r"[ \t]*\n[ \t]*(?![-*|\d])", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    out, cur, size = [], [], 0
    for para in filter(None, paras):
        words = len(para.split())
        if cur and size + words > MAX_WORDS:
            out.append("\n".join(cur))
            cur, size = [], 0
        cur.append(para)
        size += words
    if cur:
        out.append("\n".join(cur))
    return out


def build(root: Path):
    docs = root / "content/en/docs"
    glossary, titles = [], {}
    for file in sorted((docs / "reference/glossary").glob("*.md")):
        meta, body = front_matter(file.read_text(encoding="utf-8"))
        if meta.get("id") and meta.get("title"):
            titles[meta["id"]] = meta["title"]
            glossary.append((meta, body))

    chunks, terms = [], []

    def add(text, title, heading, url, source):
        chunks.append({"id": len(chunks), "title": title, "heading": heading, "url": url,
                       "source": source, "text": text})

    for meta, body in glossary:
        terms.append({"id": meta["id"], "title": meta["title"], "aka": meta["aka"]})
        text = " ".join(clean(body, titles).split())
        if text:
            add(text, meta["title"], "Glossary",
                f"https://kubernetes.io/docs/reference/glossary/?all=true#term-{meta['id']}", "glossary")

    kinds = set()
    for section in SECTIONS:
        for file in sorted((docs / "concepts" / section).rglob("*.md")):
            meta, body = front_matter(file.read_text(encoding="utf-8"))
            title = meta.get("title", file.stem)
            kinds.update(meta.get("kinds", []))
            rel = file.relative_to(docs).with_suffix("").as_posix().removesuffix("/_index")
            for path, anchor, text in split_sections(clean(body, titles)):
                if path and re.match(r"what.?s next|reading|see also", path[0].lower().replace("’", "'")):
                    continue
                for passage in pack(text):
                    if len(passage.split()) >= MIN_WORDS:
                        add(passage, title, " > ".join(path),
                            f"https://kubernetes.io/docs/{rel}/" + (f"#{anchor}" if anchor else ""), section)
    return chunks, terms, sorted(kinds)


def main():
    root = Path(sys.argv[1])
    chunks, terms, kinds = build(root)
    commit = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H %cs"],
                            capture_output=True, text=True, check=True).stdout.split()
    DATA.mkdir(exist_ok=True)
    corpus = {"source": "https://github.com/kubernetes/website", "commit": commit[0], "date": commit[1],
              "license": "CC BY 4.0, The Kubernetes Authors", "chunks": chunks}
    (DATA / "chunks.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=0), encoding="utf-8")
    (DATA / "glossary.json").write_text(json.dumps({"terms": terms, "kinds": kinds}, ensure_ascii=False, indent=0),
                                        encoding="utf-8")
    print(f"{len(chunks)} chunks, {len(terms)} glossary terms, {len(kinds)} API kinds")


if __name__ == "__main__":
    main()
