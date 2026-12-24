from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import config as config_mod
from .db import connect


def cmd_stats(con) -> None:
    q = lambda sql, *a: con.execute(sql, a).fetchall()
    total = q("SELECT COUNT(*), COALESCE(SUM(size),0) FROM files WHERE status!='gone'")[0]
    print(f"\nFiles: {total[0]:,}  ({total[1] / 1e9:.2f} GB)")
    print("\nBy shelf:")
    for r in q("SELECT shelf, COUNT(*) n, SUM(size) s FROM files WHERE status!='gone' GROUP BY shelf ORDER BY n DESC"):
        print(f"  {r['n']:>6}  {r['s'] / 1e6:>9.1f} MB  {r['shelf'] or '(root)'}")
    print("\nBy kind:")
    for r in q("SELECT kind, COUNT(*) n FROM files WHERE status!='gone' GROUP BY kind ORDER BY n DESC"):
        print(f"  {r['n']:>6}  {r['kind']}")
    print("\nStatus:")
    for r in q("SELECT status, COUNT(*) n FROM files GROUP BY status ORDER BY n DESC"):
        print(f"  {r['n']:>6}  {r['status']}")
    dups = q("SELECT COUNT(*) FROM files WHERE primary_id IS NOT NULL AND status!='gone'")[0][0]
    works = q("SELECT COUNT(*) FROM (SELECT work_key FROM files WHERE work_key IS NOT NULL AND status!='gone' "
              "GROUP BY work_key HAVING COUNT(*)>1)")[0][0]
    projects = q("SELECT COUNT(DISTINCT project) FROM files WHERE project IS NOT NULL")[0][0]
    ocr = q("SELECT COUNT(*) FROM files WHERE error LIKE 'needs OCR%'")[0][0]
    chunks = q("SELECT COUNT(*) FROM chunks")[0][0]
    print(f"\nExact duplicates hidden: {dups:,}   works with several copies/formats: {works:,}")
    print(f"Project books: {projects}   PDFs needing OCR: {ocr}   text chunks: {chunks:,}")
    b = q("SELECT COUNT(*), SUM(dup_of IS NOT NULL), SUM(local_path IS NOT NULL) FROM bookmarks")[0]
    if b[0]:
        print(f"\nBookmarks: {b[0]:,} kept  ({b[1]} duplicates, {b[2]} with an offline copy)")
        for r in q("SELECT kind, COUNT(*) n FROM bookmarks WHERE dup_of IS NULL GROUP BY kind ORDER BY n DESC"):
            print(f"  {r['n']:>6}  {r['kind']}")
    errs = q("SELECT rel_path, error FROM files WHERE status='error' LIMIT 10")
    if errs:
        print("\nFirst extraction errors:")
        for r in errs:
            print(f"  {r['rel_path']}: {r['error']}")


def cmd_ask(con, cfg, question: str, show_sources: bool) -> None:
    from .ask import ask
    sources = []
    for event in ask(con, cfg, question):
        kind = event["type"]
        if kind == "sources":
            sources = event["sources"]
        elif kind == "text":
            print(event["text"], end="", flush=True)
        elif kind == "notice":
            print(event["text"])
        elif kind == "done":
            print()
            if event["warnings"]:
                print("\nCheck these against the source:")
                for w in event["warnings"]:
                    print(f"  ! {w}")
            shown = [s for s in sources if s["n"] in event["cited"]] or ([] if event["answered"] else sources)
            if shown:
                print("\nSources" if event["answered"] else "\nClosest passages")
                for s in shown:
                    print(f"  [{s['n']}] {s['path']} › {s['locator']}")
                    if show_sources or not event["answered"]:
                        print("      " + s["text"][:600].replace("\n", "\n      "))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="kb", description="Ask your own notes and PDFs, offline")
    ap.add_argument("--config", help="path to config.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="walk library roots and record file metadata")
    pe = sub.add_parser("extract", help="extract text for new/changed files")
    pe.add_argument("--limit", type=int)
    pi = sub.add_parser("index", help="scan + extract + embed")
    pi.add_argument("--limit", type=int)
    pb = sub.add_parser("bookmarks", help="import a browser bookmarks .html export")
    pb.add_argument("file")
    pw = sub.add_parser("where", help="which file/page/link has this?")
    pw.add_argument("query", nargs="+")
    pw.add_argument("-n", type=int, default=10)
    sub.add_parser("embed", help="make search-by-meaning vectors for new passages (needs Ollama)")
    pa = sub.add_parser("ask", help="answer a question from your notes, with sources")
    pa.add_argument("question", nargs="+")
    pa.add_argument("--sources", action="store_true", help="also print the passages used")
    ps = sub.add_parser("serve", help="open the ask page on this computer")
    ps.add_argument("--port", type=int, default=8045)
    sub.add_parser("stats", help="library statistics")
    a = ap.parse_args(argv)

    cfg = config_mod.load(a.config)
    con = connect(cfg.db_path)
    t0 = time.time()
    if a.cmd in ("scan", "index"):
        from .scan import scan
        print(f"Scanning {', '.join(map(str, cfg.roots))} (read-only)…")
        print("  ", scan(con, cfg))
    if a.cmd in ("extract", "index"):
        from .extract import extract_all
        print("Extracting text…")
        print("  ", extract_all(con, cfg, limit=a.limit))
    if a.cmd in ("embed", "index"):
        from .ollama import OllamaError
        from .vectors import embed_all
        print("Making vectors…")
        try:
            print("  ", embed_all(con, cfg))
        except OllamaError as e:
            print(f"   Stopped: {e}\n   Keyword search works now. Run `python -m kb embed` later to continue.")
            if a.cmd == "embed":
                raise SystemExit(1)
    if a.cmd == "ask":
        cmd_ask(con, cfg, " ".join(a.question), a.sources)
        return
    if a.cmd == "serve":
        from .server import serve
        con.close()
        serve(cfg, a.port)
        return
    if a.cmd == "bookmarks":
        from .bookmarks import import_bookmarks
        print("  ", import_bookmarks(con, Path(a.file).expanduser(), cfg.exclude_folders))
    if a.cmd == "where":
        from .search import print_where, where
        q = " ".join(a.query)
        print_where(where(con, q, a.n), q)
        return
    if a.cmd == "stats":
        cmd_stats(con)
        return
    print(f"Done in {time.time() - t0:.1f}s. Catalog: {cfg.db_path}")
