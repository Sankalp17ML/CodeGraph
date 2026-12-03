"""SQLite metadata storage for repositories, chunks, and indexing jobs."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chunker import CodeChunk
from config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    revision TEXT NOT NULL,
    status TEXT NOT NULL,
    total_files INTEGER DEFAULT 0,
    total_chunks INTEGER DEFAULT 0,
    ignored_files_count INTEGER DEFAULT 0,
    languages TEXT DEFAULT '{}',
    source_type TEXT DEFAULT 'local',
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    repository_id TEXT NOT NULL,
    revision_id TEXT NOT NULL,
    content TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    symbol_name TEXT,
    symbol_type TEXT,
    chunk_type TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    parent_chunk_id TEXT,
    parent_class TEXT,
    child_chunk_ids TEXT,
    import_edges TEXT,
    call_edges TEXT,
    docstring TEXT,
    extra TEXT,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS indexing_jobs (
    id TEXT PRIMARY KEY,
    repository_id TEXT NOT NULL,
    status TEXT NOT NULL,
    total_chunks INTEGER DEFAULT 0,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_turns (
    id TEXT PRIMARY KEY,
    repository_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    evidence_json TEXT DEFAULT '[]',
    chunks_used INTEGER DEFAULT 0,
    revision_id TEXT DEFAULT '',
    abstained INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_repository ON chunks(repository_id);
CREATE INDEX IF NOT EXISTS idx_chunks_symbol ON chunks(symbol_name);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(chunk_type);
CREATE INDEX IF NOT EXISTS idx_jobs_repository ON indexing_jobs(repository_id);
CREATE INDEX IF NOT EXISTS idx_chat_turns_repo ON chat_turns(repository_id, created_at);
"""


class Storage:
    """SQLite storage for repositories, chunks, and indexing jobs."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or get_settings().resolved_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(repositories)").fetchall()
            }
            for col_name, col_def in {
                "ignored_files_count": "INTEGER DEFAULT 0",
                "source_type": "TEXT DEFAULT 'local'",
                "error": "TEXT",
            }.items():
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE repositories ADD COLUMN {col_name} {col_def}")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _decode_repo_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        raw_langs = data.get("languages")
        if isinstance(raw_langs, str):
            try:
                parsed = json.loads(raw_langs)
                data["languages"] = parsed if isinstance(parsed, dict) else {}
            except Exception:
                data["languages"] = {}
        elif raw_langs is None:
            data["languages"] = {}
        return data

    def create_repository(self, repo_data: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO repositories (
                    id, name, path, revision, status, total_files,
                    ignored_files_count, languages, source_type, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo_data["id"],
                    repo_data["name"],
                    repo_data["path"],
                    repo_data["revision"],
                    repo_data["status"],
                    int(repo_data.get("total_files", 0)),
                    int(repo_data.get("ignored_files_count", 0)),
                    json.dumps(repo_data.get("languages", {})),
                    repo_data.get("source_type", "local"),
                    repo_data.get("error"),
                ),
            )

    def get_repository(self, repo_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM repositories WHERE id = ?", (repo_id,)).fetchone()
            return self._decode_repo_row(row) if row else None

    def list_repositories(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM repositories ORDER BY created_at DESC, id ASC"
            ).fetchall()
            return [self._decode_repo_row(row) for row in rows]

    def update_repository_status(
        self, repo_id: str, status: str, total_chunks: int = 0, error: str | None = None
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE repositories
                SET status = ?, total_chunks = ?, error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (status, total_chunks, error, repo_id),
            )

    def delete_repository(self, repo_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chat_turns WHERE repository_id = ?", (repo_id,))
            conn.execute("DELETE FROM chunks WHERE repository_id = ?", (repo_id,))
            conn.execute("DELETE FROM indexing_jobs WHERE repository_id = ?", (repo_id,))
            conn.execute("DELETE FROM repositories WHERE id = ?", (repo_id,))

    def create_job(self, job_id: str, repository_id: str, status: str = "queued") -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO indexing_jobs (id, repository_id, status) VALUES (?, ?, ?)",
                (job_id, repository_id, status),
            )

    def update_job(
        self,
        job_id: str,
        status: str,
        total_chunks: int = 0,
        error: str | None = None,
        finished: bool = False,
    ) -> None:
        with self._conn() as conn:
            if finished:
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = ?, total_chunks = ?, error = ?,
                        updated_at = CURRENT_TIMESTAMP, finished_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (status, total_chunks, error, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = ?, total_chunks = ?, error = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (status, total_chunks, error, job_id),
                )

    def get_latest_job(self, repository_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM indexing_jobs
                WHERE repository_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (repository_id,),
            ).fetchone()
            return dict(row) if row else None

    def save_chunks(self, chunks: list[CodeChunk]) -> None:
        if not chunks:
            return
        with self._conn() as conn:
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks (
                        id, repository_id, revision_id, content, file_path, language,
                        symbol_name, symbol_type, chunk_type, line_start, line_end,
                        parent_chunk_id, parent_class, child_chunk_ids, import_edges,
                        call_edges, docstring, extra, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        chunk.metadata.repository_id,
                        chunk.metadata.revision_id,
                        chunk.content,
                        chunk.metadata.file_path,
                        chunk.metadata.language,
                        chunk.metadata.symbol_name,
                        chunk.metadata.symbol_type,
                        chunk.metadata.chunk_type.value,
                        chunk.metadata.line_start,
                        chunk.metadata.line_end,
                        chunk.metadata.parent_chunk_id,
                        chunk.metadata.parent_class,
                        json.dumps(chunk.metadata.child_chunk_ids),
                        json.dumps(chunk.metadata.import_edges),
                        json.dumps(chunk.metadata.call_edges),
                        chunk.metadata.docstring,
                        json.dumps(chunk.metadata.extra),
                        json.dumps(chunk.to_dict()),
                    ),
                )

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            return dict(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", chunk_ids
            ).fetchall()
            return [dict(row) for row in rows]

    def get_chunks_by_repository(self, repository_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE repository_id = ? ORDER BY file_path, line_start, id",
                (repository_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_chunks_by_repository(self, repository_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chunks WHERE repository_id = ?", (repository_id,))

    def save_chat_turn(self, turn: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO chat_turns (
                    id, repository_id, question, answer, citations_json,
                    evidence_json, chunks_used, revision_id, abstained
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn["id"],
                    turn["repository_id"],
                    turn["question"],
                    turn["answer"],
                    json.dumps(turn.get("citations", [])),
                    json.dumps(turn.get("evidence", [])),
                    int(turn.get("chunks_used", 0)),
                    turn.get("revision_id", ""),
                    1 if turn.get("abstained") else 0,
                ),
            )

    def list_chat_turns(self, repository_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT *, rowid AS _rid FROM chat_turns
                    WHERE repository_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                )
                ORDER BY created_at ASC, _rid ASC
                """,
                (repository_id, limit),
            ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                d.pop("_rid", None)
                d["citations"] = json.loads(d.pop("citations_json", "[]") or "[]")
                d["evidence"] = json.loads(d.pop("evidence_json", "[]") or "[]")
                d["abstained"] = bool(d.get("abstained", 0))
                result.append(d)
            return result

    def delete_chat_turns_by_repository(self, repository_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chat_turns WHERE repository_id = ?", (repository_id,))
