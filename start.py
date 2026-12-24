"""Sets up the app the first time, then starts it: python start.py"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def check():
    if sys.version_info < (3, 11):
        sys.exit("This app needs Python 3.11 or later. Get it from python.org.")
    node = shutil.which("node")
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip() if node else ""
    if not node or tuple(int(x) for x in version.lstrip("v").split(".")[:2]) < (22, 7):
        sys.exit(f"This app needs Node.js 22.7 or later{f' (you have {version})' if version else ''}. Get it from nodejs.org.")


def install():
    """Installs the packages again only when one of the lists has changed."""
    lists = b"".join((ROOT / name).read_bytes() for name in ("requirements.txt", "package.json", "package-lock.json"))
    stamp, wanted = VENV / "installed.txt", hashlib.sha256(lists).hexdigest()
    if stamp.exists() and stamp.read_text() == wanted:
        return
    print("Installing packages. This takes a few minutes the first time.")
    if not PYTHON.exists():
        venv.create(VENV, with_pip=True)
    subprocess.run([PYTHON, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", ROOT / "requirements.txt"], check=True)
    subprocess.run([shutil.which("npm"), "ci", "--no-audit", "--no-fund"], cwd=ROOT, check=True)
    stamp.write_text(wanted)


def open_when_ready(address):
    for _ in range(60):
        time.sleep(0.5)
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(address, timeout=2).close()
        except OSError:
            continue
        webbrowser.open(address)
        return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--install-only", action="store_true", help="set up, then stop")
    options = parser.parse_args()
    check()
    try:
        install()
    except subprocess.CalledProcessError:
        sys.exit("The packages did not install. The message above says why. Run this again once it is fixed.")
    if not options.install_only:
        address = f"http://127.0.0.1:{options.port}/"
        print(f"The app is at {address} Press Ctrl+C here to stop it.")
        if not options.no_browser:
            threading.Thread(target=open_when_ready, args=(address,), daemon=True).start()
        try:
            subprocess.run([PYTHON, "-m", "uvicorn", "hub.app:app", "--port", str(options.port), "--log-level", "warning"], cwd=ROOT)
        except KeyboardInterrupt:
            pass
