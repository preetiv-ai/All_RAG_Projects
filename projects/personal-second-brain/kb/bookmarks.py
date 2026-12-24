"""Import a Netscape-format browser bookmarks export."""
from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_PARAMS = {"mcp_token", "fbclid", "gclid", "dclid", "igshid", "mc_cid", "mc_eid", "_hsenc",
                   "_hsmi", "mkt_tok", "ref_src", "ref_url", "si", "trk", "trackingid", "rcm",
                   "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
                   "utm_reader", "source"}
COURSE_HOSTS = ("stanford.edu", "berkeley.edu", "mit.edu", "edx.org", "coursera.org", "udacity.com",
                "udemy.com", "harvard.edu", "cornell.edu", "caltech.edu", "deeplearning.ai",
                "kaggle.com/learn", "skills.google", "cloudskillsboost", "learn.microsoft.com",
                "illinois.edu", "cmu.edu")
ARTICLE_HOSTS = ("medium.com", "substack.com", "towardsdatascience.com", "dev.to", "analyticsvidhya.com",
                 "geeksforgeeks.org", "thecleverprogrammer.com", "hashnode")


def clean_url(url: str) -> str:
    u = urlparse(url.strip())
    q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
         if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")]
    return urlunparse(u._replace(query=urlencode(q)))


def norm_url(url: str) -> str:
    u = urlparse(url)
    host = u.netloc.lower().removeprefix("www.")
    q = parse_qsl(u.query, keep_blank_values=True)
    if host == "github.com":
        q = [(k, v) for k, v in q if k not in ("tab",)]
    path = u.path.rstrip("/")
    return f"{host}{path}" + (f"?{urlencode(sorted(q))}" if q else "")


def kind_of(url: str, folder: str) -> str:
    u = urlparse(url)
    host = u.netloc.lower().removeprefix("www.")
    full = host + u.path.lower()
    if host == "github.com":
        return "repo" if len([p for p in u.path.split("/") if p]) >= 2 else "profile"
    if host in ("youtube.com", "youtu.be", "m.youtube.com"):
        return "video"
    if "seek.com" in host or "/jobs/" in full:
        return "job"
    if host.endswith("linkedin.com"):
        return "course" if "/learning/" in full else "profile"
    if any(h in full for h in COURSE_HOSTS):
        return "course"
    if any(h in host for h in ARTICLE_HOSTS):
        return "article"
    if host in ("arxiv.org", "nature.com", "openreview.net", "aclanthology.org", "papers.nips.cc") \
            or "paper" in folder.lower():
        return "paper"
    if host.startswith(("docs.", "learn.")) or host.endswith(("readthedocs.io", ".org")):
        return "doc"
    return "other"


def parse(path: Path) -> list[dict]:
    src = path.read_text(encoding="utf-8", errors="ignore")
    src = re.sub(r'ICON(_URI)?="[^"]*"', "", src)
    tok = re.compile(r'<DT><H3[^>]*>(.*?)</H3>|<DT><A HREF="([^"]*)"([^>]*)>(.*?)</A>|</DL>', re.S | re.I)
    stack: list[str] = []
    out = []
    for m in tok.finditer(src):
        if m.group(1) is not None:
            stack.append(html.unescape(m.group(1)).strip())
        elif m.group(2) is not None:
            added = re.search(r'ADD_DATE="(\d+)"', m.group(3) or "")
            out.append({"url": html.unescape(m.group(2)), "title": html.unescape(m.group(4)).strip(),
                        "folder_parts": list(stack), "added": int(added.group(1)) if added else None})
        elif stack:
            stack.pop()
    return out


def _is_excluded(parts: list[str], excluded: list[str]) -> bool:
    ex = {e.strip().lower() for e in excluded}
    return any(p.strip().lower() in ex for p in parts)


def _local_index(con) -> dict[str, str]:
    """normalized repo-ish name -> local path (project folders and zip files)."""
    idx: dict[str, str] = {}

    def norm(s: str) -> str:
        s = s.lower()
        s = re.sub(r"\.zip$", "", s)
        s = re.sub(r"[-_](main|master)$", "", s)
        return re.sub(r"[^0-9a-z]+", "", s)

    for (proj, root) in con.execute("SELECT DISTINCT project, root FROM files WHERE project IS NOT NULL"):
        idx.setdefault(norm(proj.rsplit("/", 1)[-1]), f"{root}/{proj}")
    for (title, abs_path) in con.execute("SELECT title, abs_path FROM files WHERE kind='archive'"):
        idx.setdefault(norm(title), abs_path)
    for (rel, root) in con.execute("SELECT DISTINCT rel_path, root FROM files"):
        parts = rel.split("/")
        for i in range(1, len(parts)):          # every directory name on the way
            idx.setdefault(norm(parts[i - 1]), f"{root}/{'/'.join(parts[:i])}")
    idx.pop("", None)
    return idx


def import_bookmarks(con, path: Path, excluded: list[str], log=print) -> dict:
    items = parse(path)
    con.execute("DELETE FROM bookmarks")
    con.execute("DELETE FROM bookmarks_fts")
    local = _local_index(con)
    first_by_norm: dict[str, int] = {}
    stats = {"total": len(items), "excluded": 0, "kept": 0, "duplicates": 0, "tracking_stripped": 0,
             "local_matches": 0}
    for it in items:
        parts = [p for p in it["folder_parts"] if p not in ("Bookmarks Bar", "Other Bookmarks")] \
            or it["folder_parts"]
        if _is_excluded(it["folder_parts"], excluded):
            stats["excluded"] += 1
            continue
        url = clean_url(it["url"])
        if url != it["url"]:
            stats["tracking_stripped"] += 1
        n = norm_url(url)
        folder = " / ".join(parts)
        dup = first_by_norm.get(n)
        u = urlparse(url)
        local_path = None
        if u.netloc.lower().endswith("github.com"):
            segs = [s for s in u.path.split("/") if s]
            if len(segs) >= 2:
                key = re.sub(r"[^0-9a-z]+", "", segs[1].lower())
                local_path = local.get(key) if len(key) >= 4 else None
        cur = con.execute(
            """INSERT INTO bookmarks(url, norm_url, title, folder, domain, kind, added, dup_of, local_path)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (url, n, it["title"] or url, folder, u.netloc.lower().removeprefix("www."),
             kind_of(url, folder), it["added"], dup, local_path),
        )
        if dup is None:
            first_by_norm[n] = cur.lastrowid
            con.execute("INSERT INTO bookmarks_fts(title, folder, url, text, bm_id) VALUES (?,?,?,?,?)",
                        (it["title"], folder, url, "", cur.lastrowid))
            if local_path:
                stats["local_matches"] += 1
        else:
            stats["duplicates"] += 1
        stats["kept"] += 1
    con.commit()
    return stats
