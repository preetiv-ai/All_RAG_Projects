"""Download the ICDAR 2013 table competition PDFs and their hand-made ground truth.

67 real US and EU government PDFs, taken from a pinned commit of tabulapdf/tabula-java.
"""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/tabulapdf/tabula-java"
COMMIT = "2cdf3b4fd3f7e921dca8cc6814cdd9316be40f0f"
SUB = "src/test/resources/technology/tabula/icdar2013-dataset"


def main(dest="corpus"):
    dest = Path(dest)
    if list(dest.glob("*.pdf")):
        print(f"{dest} already has PDFs")
        return
    tmp = Path(".corpus-src")
    run = lambda *a: subprocess.run(a, check=True)
    if not tmp.exists():
        run("git", "init", "-q", str(tmp))
        run("git", "-C", str(tmp), "remote", "add", "origin", REPO)
        run("git", "-C", str(tmp), "config", "core.sparseCheckout", "true")
        (tmp / ".git/info/sparse-checkout").write_text(SUB + "/\n")
        run("git", "-C", str(tmp), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
        run("git", "-C", str(tmp), "checkout", "-q", "FETCH_HEAD")
    dest.mkdir(exist_ok=True)
    n = 0
    for f in sorted((tmp / SUB).glob("*/*")):
        if f.suffix == ".pdf" or f.name.endswith("-str.xml"):
            (dest / f.name).write_bytes(f.read_bytes())
            n += f.suffix == ".pdf"
    print(f"{n} PDFs in {dest}/")


if __name__ == "__main__":
    main(*sys.argv[1:])
