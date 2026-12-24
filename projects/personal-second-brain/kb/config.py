from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

REPO = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    roots: list[Path]
    skip_dirs: set[str]
    project_dirs: list[str]
    max_pdf_pages: int = 600
    max_file_mb: int = 200
    chunk_chars: int = 1500
    exclude_folders: list[str] = field(default_factory=list)
    dataset_dirs: set[str] = field(default_factory=set)
    dataset_min_files: int = 200
    data_dir: Path = REPO / "data"
    ollama_url: str = "http://127.0.0.1:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "qwen3:8b"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "catalog.db"


def load(path: str | os.PathLike | None = None) -> Config:
    p = Path(path) if path else REPO / "config.toml"
    if not p.exists():
        p = REPO / "config.example.toml"
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    lib, ext, bm, data, models = (
        raw.get(k, {}) for k in ("library", "extract", "bookmarks", "data", "models"))

    # A relative root is relative to this folder, wherever the command is run from.
    roots = [(REPO / os.path.expanduser(r)).resolve() for r in lib.get("roots", [])]
    data_dir = Path(os.path.expanduser(data.get("dir", "data")))
    if not data_dir.is_absolute():
        data_dir = REPO / data_dir
    data_dir = data_dir.resolve()

    # Safety: the catalog must never live inside a read-only library root.
    for r in roots:
        if data_dir == r or r in data_dir.parents:
            raise SystemExit(f"data dir {data_dir} is inside library root {r}; refusing (library is read-only)")

    return Config(
        roots=roots,
        skip_dirs=set(lib.get("skip_dirs", [])),
        project_dirs=list(lib.get("project_dirs", [])),
        max_pdf_pages=int(ext.get("max_pdf_pages", 600)),
        max_file_mb=int(ext.get("max_file_mb", 200)),
        chunk_chars=int(ext.get("chunk_chars", 1500)),
        exclude_folders=list(bm.get("exclude_folders", [])),
        dataset_dirs={d.lower() for d in lib.get("dataset_dirs",
                      ["dataset", "datasets", "data", "_data", "processed", "raw", "images", "imgs"])},
        dataset_min_files=int(lib.get("dataset_min_files", 200)),
        data_dir=data_dir,
        ollama_url=models.get("ollama_url", Config.ollama_url).rstrip("/"),
        embed_model=models.get("embed", Config.embed_model),
        chat_model=models.get("chat", Config.chat_model),
    )
