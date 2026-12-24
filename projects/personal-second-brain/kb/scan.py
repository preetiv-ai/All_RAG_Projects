"""Walk library roots (read-only) and record file metadata."""
from __future__ import annotations

import hashlib
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from .config import Config

KINDS = {
    "pdf": {"pdf"},
    "ebook": {"epub", "mobi", "azw3", "djvu"},
    "notebook": {"ipynb"},
    "doc": {"docx", "doc", "odt", "rtf"},
    "slides": {"pptx", "ppt", "key", "odp"},
    "code": {"py", "js", "ts", "tsx", "jsx", "java", "c", "cpp", "h", "hpp", "cs", "go", "rs", "rb",
             "php", "r", "m", "scala", "kt", "swift", "sh", "bash", "zsh", "sql", "css", "scss",
             "yaml", "yml", "toml", "ini", "cfg", "dockerfile", "ps1", "lua", "jl"},
    "text": {"md", "markdown", "txt", "rst", "tex", "org", "skill"},
    "web": {"html", "htm", "xhtml"},
    "data": {"csv", "tsv", "json", "jsonl", "xml", "xlsx", "xls", "parquet"},
    "image": {"png", "jpg", "jpeg", "gif", "svg", "webp", "heic", "bmp", "tiff"},
    "archive": {"zip", "tar", "gz", "tgz", "7z", "rar", "bz2"},
    "media": {"mp4", "mov", "mkv", "mp3", "wav", "m4a", "webm"},
}
EXT_KIND = {e: k for k, exts in KINDS.items() for e in exts}
DOC_KINDS = {"pdf", "ebook", "doc", "slides"}   # kinds whose titles group as "works"
SKIP_FILES = {".DS_Store", "Thumbs.db", "desktop.ini", "Icon\r"}


def kind_of(ext: str) -> str:
    return EXT_KIND.get(ext, "other")


_TS = re.compile(r"[_ ]\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$")      # _25_07_09_07_48_23
_COPY = re.compile(r"(\s+copy(\s*\d+)?|\s*\(\d+\)|\s+\d)$", re.I)   # ' copy', ' (1)', ' 2'


def work_key(title: str, kind: str) -> str | None:
    if kind not in DOC_KINDS:
        return None
    t = title.strip()
    for _ in range(3):
        t = _COPY.sub("", _TS.sub("", t)).strip()
    t = re.sub(r"[^0-9a-z]+", " ", t.lower()).strip()
    return t if len(t) >= 8 else None


def quick_hash(path: Path, size: int) -> str:
    """size + sha1 of the first and last MB. Read-only."""
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), os.SEEK_END)
            h.update(f.read(1 << 20))
    return h.hexdigest()


def _dataset_file_count(d: Path, cap: int = 100_000) -> int:
    n = 0
    for _, _, files in os.walk(d):
        n += len(files)
        if n >= cap:
            break
    return n


def dataset_summary(d: Path) -> tuple[int, int, str]:
    """(file count, total bytes, human summary) for a dataset folder. Read-only."""
    from collections import Counter
    exts, subdirs, total, n = Counter(), Counter(), 0, 0
    for dp, _, files in os.walk(d):
        rel = os.path.relpath(dp, d)
        for f in files:
            n += 1
            exts[f.rsplit(".", 1)[-1].lower() if "." in f else "(none)"] += 1
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
            if rel != ".":
                subdirs['/'.join(rel.split(os.sep)[:2])] += 1
    lines = [f"Dataset folder with {n:,} files ({total / 1e6:.1f} MB)",
             "File types: " + ", ".join(f"{e} {c:,}" for e, c in exts.most_common(8))]
    if subdirs:
        lines.append("Subfolders: " + ", ".join(f"{s} ({c:,})" for s, c in subdirs.most_common(30)))
    return n, total, "\n".join(lines)


def _record_dataset(con, root: Path, dpath: Path, now: float, proj: str | None = None) -> None:
    st = dpath.stat()
    rel = os.path.relpath(dpath, root)
    parts = rel.split(os.sep)
    row = con.execute("SELECT id, mtime FROM files WHERE abs_path=?", (str(dpath),)).fetchone()
    n, total, _ = dataset_summary(dpath)
    title = f"{parts[-2]} / {parts[-1]}" if len(parts) > 1 else parts[-1]
    if row is None:
        con.execute(
            """INSERT INTO files(abs_path, root, rel_path, shelf, project, title, ext, kind, size, mtime,
               status, seen_at) VALUES (?,?,?,?,?,?,'','dataset',?,?,'new',?)""",
            (str(dpath), str(root), rel, parts[0], proj, title, total, st.st_mtime, now))
    else:
        con.execute("UPDATE files SET size=?, mtime=?, seen_at=?, status=CASE WHEN mtime!=? THEN 'new' "
                    "WHEN status='gone' THEN 'new' ELSE status END WHERE id=?",
                    (total, st.st_mtime, now, st.st_mtime, row["id"]))


def scan(con, cfg: Config, log=print) -> dict:
    now = time.time()
    seen = 0
    for root in cfg.roots:
        if not root.is_dir():
            log(f"! root not found: {root}")
            continue
        project_of: dict[str, str | None] = {}
        proj_dirs = {p.strip("/") for p in cfg.project_dirs}
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = os.path.relpath(dirpath, root)
            rel_dir = "" if rel_dir == "." else rel_dir
            is_git = ".git" in dirnames
            dirnames[:] = sorted(d for d in dirnames if d not in cfg.skip_dirs and not d.startswith("."))

            parent = os.path.dirname(rel_dir) if rel_dir else None
            proj = project_of.get(parent) if parent is not None else None
            parts = rel_dir.split(os.sep) if rel_dir else []
            if proj is None and len(parts) == 2 and parts[0] in proj_dirs:
                proj = rel_dir
            if proj is None and is_git and rel_dir:
                proj = rel_dir
            project_of[rel_dir] = proj
            # dataset folders become ONE catalog entry instead of thousands of files
            for d in [d for d in dirnames if d.lower() in cfg.dataset_dirs]:
                dpath = Path(dirpath) / d
                if _dataset_file_count(dpath) >= cfg.dataset_min_files:
                    dirnames.remove(d)
                    seen += 1
                    _record_dataset(con, root, dpath, now, proj)

            for name in filenames:
                if name in SKIP_FILES or name.startswith("._") or name.startswith("~$"):
                    continue
                p = Path(dirpath) / name
                try:
                    st = p.stat()
                except OSError:
                    continue
                rel = os.path.join(rel_dir, name) if rel_dir else name
                stem, dot, ext = name.rpartition(".")
                if not dot:
                    stem, ext = name, ""
                ext = ext.lower()
                kind = kind_of(ext)
                shelf = parts[0] if parts else ""
                row = con.execute("SELECT id, size, mtime FROM files WHERE abs_path=?", (str(p),)).fetchone()
                if row is None:
                    con.execute(
                        """INSERT INTO files(abs_path, root, rel_path, shelf, project, title, ext, kind,
                           size, mtime, work_key, status, seen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,'new',?)""",
                        (str(p), str(root), rel, shelf, proj, stem, ext, kind, st.st_size, st.st_mtime,
                         work_key(stem, kind), now),
                    )
                else:
                    changed = row["size"] != st.st_size or row["mtime"] != st.st_mtime
                    con.execute(
                        """UPDATE files SET size=?, mtime=?, project=?, seen_at=?,
                           status=CASE WHEN ? THEN 'new' WHEN status='gone' THEN 'new' ELSE status END,
                           content_hash=CASE WHEN ? THEN NULL ELSE content_hash END
                           WHERE id=?""",
                        (st.st_size, st.st_mtime, proj, now, changed, changed, row["id"]),
                    )
                seen += 1
                if seen % 2000 == 0:
                    log(f"  scanned {seen} files…")
                    con.commit()
    gone = con.execute("UPDATE files SET status='gone' WHERE seen_at < ? AND status!='gone'", (now,)).rowcount
    con.commit()
    dups = mark_duplicates(con)
    con.commit()
    return {"seen": seen, "gone": gone, "duplicates": dups}


def mark_duplicates(con) -> int:
    """Hash only files whose size collides, then point copies at one primary."""
    rows = con.execute(
        "SELECT id, abs_path, size, content_hash FROM files WHERE status!='gone' AND size>0 AND kind!='dataset' "
        "AND size IN (SELECT size FROM files WHERE status!='gone' GROUP BY size HAVING COUNT(*)>1)"
    ).fetchall()
    by_hash: dict[str, list] = defaultdict(list)
    for r in rows:
        h = r["content_hash"]
        if not h:
            try:
                h = quick_hash(Path(r["abs_path"]), r["size"])
            except OSError:
                continue
            con.execute("UPDATE files SET content_hash=? WHERE id=?", (h, r["id"]))
        by_hash[h].append(r)
    con.execute("UPDATE files SET primary_id=NULL")
    n = 0
    for group in by_hash.values():
        if len(group) < 2:
            continue
        # primary = shortest path without 'copy'/' 2' markers, then alphabetical
        group.sort(key=lambda r: (bool(re.search(r"copy| \d\.|\(\d\)", r["abs_path"], re.I)),
                                  len(r["abs_path"]), r["abs_path"]))
        for r in group[1:]:
            con.execute("UPDATE files SET primary_id=? WHERE id=?", (group[0]["id"], r["id"]))
            n += 1
    # A copy that has become the main one (its original was deleted or edited) still needs reading.
    con.execute("UPDATE files SET status='new', error=NULL "
                "WHERE status='skipped' AND error='duplicate' AND primary_id IS NULL")
    return n
