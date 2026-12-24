"""Extract text with locators (page, slide, cell, lines…). Files are opened read-only."""
from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path
from typing import Iterator

from .config import Config

Chunk = tuple[str, str]  # (locator, text)
MAX_CHUNKS_PER_FILE = 3000
MAX_TEXT_BYTES = 5 << 20


def split_text(text: str, size: int) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= size:
        return [text] if text else []
    out, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        while len(para) > size:
            if buf:
                out.append(buf)
                buf = ""
            out.append(para[:size])
            para = para[size:]
        if len(buf) + len(para) + 2 > size and buf:
            out.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        out.append(buf)
    return out


def _read_text(p: Path) -> str:
    with open(p, "rb") as f:
        raw = f.read(MAX_TEXT_BYTES)
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


# ---------- per-format extractors ----------

def ex_pdf(p: Path, cfg: Config) -> Iterator[Chunk]:
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz
    with fitz.open(p) as doc:
        if doc.needs_pass:
            raise ValueError("encrypted PDF")
        chars = 0
        for i, page in enumerate(doc):
            if i >= cfg.max_pdf_pages:
                break
            t = page.get_text("text")
            chars += len(t.strip())
            for piece in split_text(t, cfg.chunk_chars * 2):
                yield f"p. {i + 1}", piece
        if chars < 50 * min(len(doc), 5):
            raise NeedsOCR(f"{len(doc)} pages, almost no text layer")


class NeedsOCR(Exception):
    pass


def _html_text(html: str | bytes) -> tuple[str, str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "noscript"]):
        t.decompose()
    h = soup.find(["h1", "h2", "h3", "title"])
    return (h.get_text(" ", strip=True)[:80] if h else ""), soup.get_text("\n", strip=True)


def ex_epub(p: Path, cfg: Config) -> Iterator[Chunk]:
    with zipfile.ZipFile(p) as z:
        names = set(z.namelist())
        order: list[str] = []
        try:
            container = z.read("META-INF/container.xml").decode("utf-8", "ignore")
            opf_path = re.search(r'full-path="([^"]+)"', container).group(1)
            opf = z.read(opf_path).decode("utf-8", "ignore")
            base = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""
            items = {m.group(1): m.group(2) for m in
                     re.finditer(r'<item\b[^>]*?id="([^"]+)"[^>]*?href="([^"]+)"', opf)}
            items.update({m.group(2): m.group(1) for m in
                          re.finditer(r'<item\b[^>]*?href="([^"]+)"[^>]*?id="([^"]+)"', opf)})
            for idref in re.findall(r'<itemref\b[^>]*?idref="([^"]+)"', opf):
                href = items.get(idref)
                if href and base + href in names:
                    order.append(base + href)
        except Exception:
            pass
        if not order:
            order = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        for i, name in enumerate(order, 1):
            head, text = _html_text(z.read(name))
            loc = f"ch {i}" + (f": {head}" if head else "")
            for piece in split_text(text, cfg.chunk_chars):
                yield loc, piece


def ex_docx(p: Path, cfg: Config) -> Iterator[Chunk]:
    import docx
    d = docx.Document(str(p))
    section, buf = "start", []

    def flush():
        for piece in split_text("\n".join(buf), cfg.chunk_chars):
            yield f"§ {section}", piece

    for para in d.paragraphs:
        style = (para.style.name or "") if para.style is not None else ""
        if style.lower().startswith(("heading", "title")) and para.text.strip():
            yield from flush()
            section, buf = para.text.strip()[:80], []
        elif para.text.strip():
            buf.append(para.text)
    for t in d.tables:
        for row in t.rows:
            buf.append(" | ".join(c.text.strip() for c in row.cells))
    yield from flush()


def ex_pptx(p: Path, cfg: Config) -> Iterator[Chunk]:
    from pptx import Presentation
    prs = Presentation(str(p))
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            texts.append(slide.notes_slide.notes_text_frame.text)
        t = "\n".join(x for x in texts if x.strip())
        if t:
            yield f"slide {i}", t[: cfg.chunk_chars * 2]


def ex_ipynb(p: Path, cfg: Config) -> Iterator[Chunk]:
    nb = json.loads(_read_text(p))
    cells = nb.get("cells") or (nb.get("worksheets") or [{}])[0].get("cells", [])
    start, buf = 1, ""
    for i, c in enumerate(cells, 1):
        src = c.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        if not src.strip():
            continue
        if buf and len(buf) + len(src) > cfg.chunk_chars:
            yield f"cells {start}-{i - 1}", buf
            start, buf = i, ""
        buf += ("\n\n" if buf else "") + src
    if buf:
        yield f"cells {start}-{len(cells)}", buf


def ex_code(p: Path, cfg: Config) -> Iterator[Chunk]:
    lines = _read_text(p).splitlines()
    start, buf = 1, []
    size = 0
    for i, line in enumerate(lines, 1):
        buf.append(line)
        size += len(line) + 1
        if size >= cfg.chunk_chars:
            yield f"L{start}-{i}", "\n".join(buf)
            start, buf, size = i + 1, [], 0
    if any(l.strip() for l in buf):
        yield f"L{start}-{len(lines)}", "\n".join(buf)


def ex_text(p: Path, cfg: Config) -> Iterator[Chunk]:
    text = _read_text(p)
    if p.suffix.lower() in (".md", ".markdown"):
        parts = re.split(r"(?m)^(#{1,4} .+)$", text)
        section, doc_title = "start", ""
        for part in parts:
            if re.match(r"^#{1,4} ", part):
                section = part.lstrip("# ").strip()[:80]
                # Keep the note's main title with every section: it often holds the date or topic.
                if part.startswith("# "):
                    doc_title = section
                elif doc_title:
                    section = f"{doc_title} › {section}"
                continue
            for piece in split_text(part, cfg.chunk_chars):
                yield f"§ {section}", piece
    else:
        for i, piece in enumerate(split_text(text, cfg.chunk_chars), 1):
            yield f"part {i}", piece


def ex_web(p: Path, cfg: Config) -> Iterator[Chunk]:
    _, text = _html_text(_read_text(p))
    for i, piece in enumerate(split_text(text, cfg.chunk_chars), 1):
        yield f"part {i}", piece


def ex_archive(p: Path, cfg: Config) -> Iterator[Chunk]:
    if p.suffix.lower() != ".zip":
        return
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
    listing = "\n".join(names[:3000])
    for piece in split_text(listing, cfg.chunk_chars * 2):
        yield "zip listing", piece


def ex_data(p: Path, cfg: Config) -> Iterator[Chunk]:
    if p.suffix.lower() in (".csv", ".tsv", ".json", ".jsonl", ".xml"):
        yield "head", _read_text(p)[: cfg.chunk_chars * 2]


def ex_dataset(p: Path, cfg: Config) -> Iterator[Chunk]:
    from .scan import dataset_summary
    yield "dataset summary", dataset_summary(p)[2]


EXTRACTORS = {
    "dataset": ex_dataset,
    "pdf": ex_pdf, "ebook": ex_epub, "doc": ex_docx, "slides": ex_pptx, "notebook": ex_ipynb,
    "code": ex_code, "text": ex_text, "web": ex_web, "archive": ex_archive, "data": ex_data,
}
SUPPORTED_EXT = {"pdf", "epub", "docx", "pptx", "ipynb"}  # plus every code/text/web/zip/data ext


def _extractor(row):
    kind, ext = row["kind"], row["ext"]
    if kind in ("ebook",) and ext != "epub":
        return None
    if kind == "doc" and ext != "docx":
        return None
    if kind == "slides" and ext != "pptx":
        return None
    return EXTRACTORS.get(kind)


def extract_all(con, cfg: Config, limit: int | None = None, log=print) -> dict:
    rows = con.execute(
        "SELECT * FROM files WHERE status='new' AND primary_id IS NULL ORDER BY shelf, rel_path"
    ).fetchall()
    # duplicates are never extracted: they point at their primary
    con.execute("UPDATE files SET status='skipped', error='duplicate' WHERE status='new' AND primary_id IS NOT NULL")
    if limit:
        rows = rows[:limit]
    stats = {"indexed": 0, "name_only": 0, "needs_ocr": 0, "error": 0}
    t0 = time.time()
    for n, row in enumerate(rows, 1):
        fid, p = row["id"], Path(row["abs_path"])
        old = [r[0] for r in con.execute("SELECT id FROM chunks WHERE file_id=?", (fid,))]
        if old:
            # One pass: chunk_id is not indexed in FTS5, so each DELETE reads the whole table.
            con.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id=?)", (fid,))
            con.execute("DELETE FROM chunks WHERE file_id=?", (fid,))
        path_label = row["rel_path"]
        # every file is findable by its name and path, even without extracted text
        chunks: list[Chunk] = [("name", f"{row['title']}\n{path_label}")]
        status, err = "indexed", None
        fn = _extractor(row)
        too_big = row["kind"] != "dataset" and row["size"] > cfg.max_file_mb * (1 << 20)
        if fn is None or too_big:
            stats["name_only"] += 1
            if fn is not None:
                err = "too large for text extraction"
        else:
            try:
                for i, ch in enumerate(fn(p, cfg)):
                    if i >= MAX_CHUNKS_PER_FILE:
                        break
                    if ch[1].strip():
                        chunks.append(ch)
                stats["indexed"] += 1
            except NeedsOCR as e:
                err = f"needs OCR: {e}"
                stats["needs_ocr"] += 1
            except ImportError:  # a missing package is a setup problem, not a bad file
                con.commit()
                raise
            except Exception as e:  # keep going; record the problem
                status, err = "error", f"{type(e).__name__}: {e}"[:300]
                stats["error"] += 1
        for ordn, (loc, text) in enumerate(chunks):
            cur = con.execute("INSERT INTO chunks(file_id, ord, locator, text) VALUES (?,?,?,?)",
                              (fid, ordn, loc, text))
            con.execute("INSERT INTO chunks_fts(title, path, locator, text, chunk_id) VALUES (?,?,?,?,?)",
                        (row["title"], path_label, loc, text, cur.lastrowid))
        con.execute("UPDATE files SET status=?, error=?, indexed_mtime=mtime WHERE id=?", (status, err, fid))
        if n % 25 == 0:
            con.commit()
            rate = n / max(time.time() - t0, 1e-6)
            log(f"  {n}/{len(rows)} files  ({rate:.1f}/s)  last: {path_label[:70]}")
    con.commit()
    return stats
