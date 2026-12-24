"""Keyword 'where is X?' search over files and bookmarks (SQLite FTS5, no AI needed)."""
from __future__ import annotations

import re
from collections import OrderedDict


def _fts_query(q: str, mode: str) -> str:
    toks = [t for t in re.findall(r"\w+", q.lower()) if len(t) > 1]
    if not toks:
        return ""
    return (" " if mode == "and" else " OR ").join(f'"{t}"' for t in toks)


def where(con, query: str, limit: int = 10) -> dict:
    files: "OrderedDict[int, dict]" = OrderedDict()
    for mode in ("and", "or"):
        fq = _fts_query(query, mode)
        if not fq:
            break
        rows = con.execute(
            """SELECT c.file_id, c.locator, f.rel_path, f.root, f.title, f.kind, f.shelf,
                      bm25(chunks_fts, 6.0, 3.0, 1.0, 1.0) AS score,
                      snippet(chunks_fts, 3, '[', ']', ' … ', 14) AS snip
               FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.chunk_id
               JOIN files f ON f.id = c.file_id
               WHERE chunks_fts MATCH ? AND f.status != 'gone' AND f.primary_id IS NULL
               ORDER BY score LIMIT 400""",
            (fq,),
        ).fetchall()
        for r in rows:
            e = files.setdefault(r["file_id"], {
                "path": r["rel_path"], "root": r["root"], "title": r["title"], "kind": r["kind"],
                "shelf": r["shelf"], "score": r["score"], "hits": []})
            if len(e["hits"]) < 3 and r["locator"] != "name":
                e["hits"].append((r["locator"], r["snip"].replace("\n", " ")))
            elif r["locator"] == "name" and not e["hits"]:
                e.setdefault("name_match", True)
        if files:
            break

    links = []
    for mode in ("and", "or"):
        fq = _fts_query(query, mode)
        if not fq:
            break
        links = con.execute(
            """SELECT b.title, b.url, b.folder, b.kind, b.local_path, bm25(bookmarks_fts, 5.0, 2.0, 1.0, 1.0) s
               FROM bookmarks_fts JOIN bookmarks b ON b.id = bookmarks_fts.bm_id
               WHERE bookmarks_fts MATCH ? ORDER BY s LIMIT ?""", (fq, limit)).fetchall()
        if links:
            break

    ranked, shown_works = [], set()
    for e in sorted(files.values(), key=lambda e: e["score"]):
        wk = con.execute("SELECT work_key FROM files WHERE rel_path=? AND root=?",
                         (e["path"], e["root"])).fetchone()[0]
        if wk and wk in shown_works:      # one result per work; other copies listed under it
            continue
        if wk:
            shown_works.add(wk)
            e["siblings"] = [r[0] for r in con.execute(
                "SELECT rel_path FROM files WHERE work_key=? AND status!='gone' AND rel_path!=?",
                (wk, e["path"]))]
        ranked.append(e)
        if len(ranked) >= limit:
            break
    return {"files": ranked, "links": [dict(r) for r in links]}


def print_where(res: dict, query: str) -> None:
    print(f'\nWhere is "{query}"?\n')
    if not res["files"] and not res["links"]:
        print("  Nothing found in the library or bookmarks.")
        return
    if res["files"]:
        print("FILES")
        for i, e in enumerate(res["files"], 1):
            print(f"  {i:>2}. [{e['kind']}] {e['path']}")
            for loc, snip in e["hits"]:
                print(f"        › {loc}: {snip[:160]}")
            if not e["hits"]:
                print("        › matched by file name / path")
            if e.get("siblings"):
                print(f"        also as: {', '.join(e['siblings'][:3])}")
    if res["links"]:
        print("\nBOOKMARKS")
        for i, b in enumerate(res["links"], 1):
            print(f"  {i:>2}. [{b['kind']}] {b['title'][:90]}")
            print(f"        {b['url'][:110]}   ({b['folder']})")
            if b["local_path"]:
                print(f"        offline copy: {b['local_path']}")
