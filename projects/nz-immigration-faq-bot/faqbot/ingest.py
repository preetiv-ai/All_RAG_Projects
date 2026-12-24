"""Collect the source text into data/pages.jsonl.

Reads two folders:
  data/law/          official legislation text, listed in manifest.json
  data/saved_pages/  web pages you saved from your own browser as .html

Immigration New Zealand's terms of use don't allow robots or scrapers, so
nothing here downloads from its website.
"""
import json
import re
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from .law import parse_law
from .parse import parse_page

ROOT = Path(__file__).resolve().parent.parent


def page_url(html):
    """The address a saved page came from."""
    soup = BeautifulSoup(html, "html.parser")
    for sel, attr in (("link[rel=canonical]", "href"), ("meta[property='og:url']", "content")):
        el = soup.select_one(sel)
        if el and el.get(attr, "").startswith("https://"):
            return el[attr]
    m = re.search(r"saved from url=\(\d+\)(https://\S+)", html)
    return m[1] if m else None


def load_law(folder):
    for law in json.loads((folder / "manifest.json").read_text()):
        text = (folder / law["file"]).read_text()
        yield {
            "url": law["url"],
            "title": law["title"],
            "fetched": law["fetched"],
            "sections": parse_law(text, law["unit"], law["stop_at"], law["skip"]),
        }


def load_saved(folder):
    for f in sorted(folder.glob("*.htm*")):
        html = f.read_text("utf-8", "replace")
        url = page_url(html)
        page = parse_page(html)
        if not url or not page["sections"]:
            print(f"  skipped {f.name}: {'no text' if url else 'no web address'} found in the file")
            continue
        page.pop("links")
        yield {"url": url, "fetched": date.fromtimestamp(f.stat().st_mtime).isoformat(), **page}


def main():
    pages = [*load_law(ROOT / "data" / "law"), *load_saved(ROOT / "data" / "saved_pages")]
    out = ROOT / "data" / "pages.jsonl"
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages))
    for p in pages:
        print(f"{len(p['sections']):4} sections  {p['title']}")


if __name__ == "__main__":
    main()
