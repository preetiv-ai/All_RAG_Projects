"""Rebuild data/*.md from a clone of https://github.com/LawCodex/nz.

LawCodex republishes official consolidations captured by the Internet Archive. NZ Acts carry
no copyright (Copyright Act 1994, s 27). This script drops the front matter, the "Notes" tail
and the "> Section X: amended by ..." history lines, which are editorial and not law.

    git clone --depth 1 https://github.com/LawCodex/nz /tmp/nz
    python scripts/prepare_data.py /tmp/nz
"""
import re
import sys
from pathlib import Path

SOURCES = {
    "holidays_act_2003.md": "acts/public/2003/2003-129-holidays-act-2003.md",
    "parental_leave_act_1987.md":
        "acts/public/1987/1987-129-parental-leave-and-employment-protection-act-1987.md",
}


def clean(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    text = re.split(r"^## Notes$", text, flags=re.M)[0]
    lines = [ln for ln in text.splitlines()
             if not ln.startswith(">") and not ln.startswith("Compare:")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


if __name__ == "__main__":
    source_root = Path(sys.argv[1])
    out = Path(__file__).resolve().parent.parent / "data"
    for name, rel in SOURCES.items():
        (out / name).write_text(clean((source_root / rel).read_text(encoding="utf-8")),
                                encoding="utf-8")
        print("wrote", out / name)
