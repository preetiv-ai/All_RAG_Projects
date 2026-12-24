"""Turn a page's HTML into headed sections of plain text."""
import re

from bs4 import BeautifulSoup

DROP = "script, style, nav, header, footer, form, noscript, svg, button, [aria-hidden=true], .breadcrumb, .breadcrumbs"
BLOCKS = ["h1", "h2", "h3", "h4", "p", "li", "tr", "dt", "dd"]


def squash(s):
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([.,;:])", r"\1", s)


def parse_page(html):
    soup = BeautifulSoup(html, "html.parser")
    links = [a["href"] for a in soup.select("a[href]")]
    h1 = soup.find("h1")
    raw = h1.get_text(" ") if h1 else (soup.title.get_text() if soup.title else "")
    title = squash(re.split(r"\s(?:::|»|\|)\s", raw)[0])
    body = soup.find("main") or soup.body or soup
    for el in body.select(DROP):
        el.decompose()
    sections, heading, lines, seen = [], "", [], set()

    def close():
        if lines:
            sections.append({"heading": heading, "text": "\n".join(lines)})

    for el in body.find_all(BLOCKS):
        if el.name[0] == "h" and el.name[1:].isdigit():
            close()
            heading, lines = squash(el.get_text(" ")), []
            if el.name == "h1":
                heading = ""
            continue
        # A nested block is reached on its own, so only take the innermost one.
        if el.find(BLOCKS) and el.name != "tr":
            continue
        if el.name != "tr" and el.find_parent("tr"):
            continue
        if el.name == "tr":
            text = " | ".join(squash(c.get_text(" ")) for c in el.find_all(["td", "th"]))
        else:
            text = squash(el.get_text(" "))
        if len(text) < 3 or (heading, text) in seen:
            continue
        seen.add((heading, text))
        lines.append("- " + text if el.name == "li" else text)
    close()
    return {"title": title, "sections": sections, "links": links}
