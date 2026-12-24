from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY,
    abs_path     TEXT UNIQUE NOT NULL,
    root         TEXT NOT NULL,
    rel_path     TEXT NOT NULL,
    shelf        TEXT NOT NULL,          -- top-level folder under the root ('' = loose at root)
    project      TEXT,                   -- project book this file belongs to, if any
    title        TEXT NOT NULL,
    ext          TEXT NOT NULL,
    kind         TEXT NOT NULL,          -- pdf, ebook, notebook, doc, slides, code, text, web, image, archive, data, other
    size         INTEGER NOT NULL,
    mtime        REAL NOT NULL,
    content_hash TEXT,                   -- size + sha1(first/last 1 MB)
    work_key     TEXT,                   -- normalized title shared by copies/format siblings
    primary_id   INTEGER,                -- NULL if this is the primary copy, else id of the primary
    status       TEXT NOT NULL DEFAULT 'new',   -- new, indexed, skipped, error, gone
    error        TEXT,
    indexed_mtime REAL,
    seen_at      REAL
);
CREATE INDEX IF NOT EXISTS files_work ON files(work_key);
CREATE INDEX IF NOT EXISTS files_hash ON files(content_hash);
CREATE INDEX IF NOT EXISTS files_shelf ON files(shelf);

CREATE TABLE IF NOT EXISTS chunks (
    id       INTEGER PRIMARY KEY,
    file_id  INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    ord      INTEGER NOT NULL,
    locator  TEXT NOT NULL,              -- 'p. 12', 'slide 4', 'cell 7', 'L120-180', 'ch: Intro', 'listing'
    text     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, path, locator, text, chunk_id UNINDEXED, tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS bookmarks (
    id         INTEGER PRIMARY KEY,
    url        TEXT NOT NULL,            -- cleaned (tracking params removed)
    norm_url   TEXT NOT NULL,            -- for duplicate detection
    title      TEXT NOT NULL,
    folder     TEXT NOT NULL,
    domain     TEXT NOT NULL,
    kind       TEXT NOT NULL,            -- repo, video, course, article, profile, job, doc, other
    added      INTEGER,
    dup_of     INTEGER,                  -- id of first bookmark with the same norm_url
    local_path TEXT,                     -- matched offline copy (file or project folder), if any
    page_text  TEXT                      -- cached offline text (phase 2+)
);
CREATE VIRTUAL TABLE IF NOT EXISTS bookmarks_fts USING fts5(
    title, folder, url, text, bm_id UNINDEXED, tokenize='porter unicode61'
);
-- One vector per passage. Deleting a passage deletes its vector.
CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model    TEXT NOT NULL,
    vec      BLOB NOT NULL               -- float16, length 1
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(db_path: Path, any_thread: bool = False) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, check_same_thread=not any_thread)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    return con
