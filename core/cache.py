from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


class Cache:
    """SQLite 缓存：HTTP 响应（搜索/README）与检索历史。"""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._schema_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._schema_lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS http_cache (
                        url TEXT PRIMARY KEY,
                        fetched_at REAL NOT NULL,
                        status INTEGER NOT NULL,
                        content_type TEXT,
                        body BLOB
                    );
                    CREATE TABLE IF NOT EXISTS search_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        query TEXT NOT NULL,
                        profile TEXT,
                        result TEXT
                    );
                    CREATE TABLE IF NOT EXISTS embeddings (
                        embedding_key TEXT PRIMARY KEY,
                        model TEXT,
                        vector TEXT,
                        created REAL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def get_http(self, url: str, ttl: float) -> dict | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT fetched_at, status, content_type, body FROM http_cache WHERE url = ?",
                (url,),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        fetched_at, status, content_type, body = row
        if time.time() - fetched_at > ttl:
            return None
        return {"status": status, "content_type": content_type or "", "body": body or b""}

    def set_http(self, url: str, status: int, content_type: str, body: bytes) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO http_cache (url, fetched_at, status, content_type, body)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(url) DO UPDATE SET
                     fetched_at=excluded.fetched_at, status=excluded.status,
                     content_type=excluded.content_type, body=excluded.body""",
                (url, time.time(), int(status), content_type or "", body or b""),
            )
            conn.commit()
        finally:
            conn.close()

    def log_search(self, query: str, profile: dict, results: dict) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO search_history (ts, query, profile, result) VALUES (?, ?, ?, ?)",
                (
                    time.time(),
                    query,
                    json.dumps(profile, ensure_ascii=False),
                    json.dumps(results, ensure_ascii=False),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_embedding(self, key: str) -> list[float] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT vector FROM embeddings WHERE embedding_key = ?", (key,)
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        try:
            value = json.loads(row[0])
        except (ValueError, TypeError):
            return None
        if isinstance(value, list) and value and all(isinstance(x, (int, float)) for x in value):
            return [float(x) for x in value]
        return None

    def set_embedding(self, key: str, model: str, vector: list[float]) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO embeddings (embedding_key, model, vector, created)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(embedding_key) DO UPDATE SET
                     model=excluded.model, vector=excluded.vector, created=excluded.created""",
                (key, model, json.dumps(vector), time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def recent_searches(self, limit: int = 20) -> list[dict]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, ts, query, result FROM search_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            conn.close()
        out = []
        for row in rows:
            item = {"id": row[0], "ts": row[1], "query": row[2], "result": None}
            try:
                item["result"] = json.loads(row[3]) if row[3] else None
            except (ValueError, TypeError):
                item["result"] = None
            out.append(item)
        return out
