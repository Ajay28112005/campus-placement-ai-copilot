"""SQLite persistence for documents, chunks and deadlines.

SQLite keeps v1 zero-setup: one file, no server. The functions here are
the only place that touches SQL, so moving to PostgreSQL later is a
small, contained change.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

from app.copilot import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    pages INTEGER NOT NULL DEFAULT 1,
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deadlines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    company TEXT,
    role TEXT,
    deadline TEXT NOT NULL,
    raw_text TEXT,
    UNIQUE(document_id, deadline, company, role)
);
"""


class Store:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # -- documents ------------------------------------------------------
    def add_document(self, name: str, chunks: list[Chunk],
                     deadlines: list[dict]) -> int:
        pages = max((c.page for c in chunks), default=1)
        cur = self.conn.execute(
            "INSERT INTO documents (name, pages) VALUES (?, ?)", (name, pages))
        doc_id = int(cur.lastrowid)
        self.conn.executemany(
            "INSERT INTO chunks (document_id, page, text) VALUES (?, ?, ?)",
            [(doc_id, c.page, c.text) for c in chunks])
        for d in deadlines:
            self.conn.execute(
                "INSERT OR IGNORE INTO deadlines "
                "(document_id, company, role, deadline, raw_text) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, d.get("company"), d.get("role"),
                 d["deadline"], d.get("raw_text")))
        self.conn.commit()
        return doc_id

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT d.id, d.name, d.pages, d.uploaded_at, "
            "COUNT(c.id) AS chunks FROM documents d "
            "LEFT JOIN chunks c ON c.document_id = d.id "
            "GROUP BY d.id ORDER BY d.id").fetchall()
        return [dict(r) for r in rows]

    def document_text(self, doc_id: int) -> str:
        rows = self.conn.execute(
            "SELECT text FROM chunks WHERE document_id = ? ORDER BY id",
            (doc_id,)).fetchall()
        return " ".join(r["text"] for r in rows)

    def document_name(self, doc_id: int) -> str | None:
        row = self.conn.execute(
            "SELECT name FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return row["name"] if row else None

    def delete_document(self, doc_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def all_chunks(self) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT d.name AS doc, c.page, c.text FROM chunks c "
            "JOIN documents d ON d.id = c.document_id ORDER BY c.id").fetchall()
        return [Chunk(doc=r["doc"], page=r["page"], text=r["text"])
                for r in rows]

    # -- deadlines ------------------------------------------------------
    def list_deadlines(self, upcoming_only: bool = False,
                       today: date | None = None) -> list[dict]:
        rows = self.conn.execute(
            "SELECT dl.id, dl.company, dl.role, dl.deadline, dl.raw_text, "
            "d.name AS document FROM deadlines dl "
            "LEFT JOIN documents d ON d.id = dl.document_id "
            "ORDER BY dl.deadline").fetchall()
        result = [dict(r) for r in rows]
        today = today or date.today()
        for item in result:
            item["days_left"] = (date.fromisoformat(item["deadline"])
                                 - today).days
        if upcoming_only:
            result = [d for d in result if d["days_left"] >= 0]
        return result
