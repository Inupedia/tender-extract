"""Concurrent-safe SQLite + TTL + LRU cache store for LLM extraction responses."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_STORE_REGISTRY_LOCK = threading.Lock()
_STORE_REGISTRY: dict[tuple[str, float, int], "LLMCacheStore"] = {}


def get_llm_cache_store(
    cache_dir: str | Path,
    *,
    ttl_hours: float = 24.0,
    max_entries: int = 10000,
) -> "LLMCacheStore":
    resolved_dir = str(Path(cache_dir).resolve())
    key = (resolved_dir, float(ttl_hours), int(max_entries))
    with _STORE_REGISTRY_LOCK:
        store = _STORE_REGISTRY.get(key)
        if store is None or not store.db_path.exists():
            store = LLMCacheStore(
                Path(cache_dir),
                ttl_hours=ttl_hours,
                max_entries=max_entries,
            )
            _STORE_REGISTRY[key] = store
        return store


class LLMCacheStore:
    """SQLite-backed LLM response cache with WAL concurrency, TTL expiry, and LRU eviction."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        ttl_hours: float = 24.0,
        max_entries: int = 10000,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.db_path = self.cache_dir / "llm_cache.sqlite3"
        self.legacy_json_path = self.cache_dir / "llm_cache.json"
        self.ttl_seconds = max(0.0, float(ttl_hours)) * 3600.0
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._initialized = False
        self._ensure_initialized()

    def _connect(self) -> sqlite3.Connection:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _ensure_initialized(self) -> None:
        with self._lock:
            if self._initialized and self.db_path.exists():
                return
            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS llm_cache (
                            cache_key TEXT PRIMARY KEY,
                            payload TEXT NOT NULL,
                            created_at REAL NOT NULL,
                            last_accessed_at REAL NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_llm_cache_accessed ON llm_cache(last_accessed_at)"
                    )
                self._initialized = True
                if self.legacy_json_path.exists():
                    self._migrate_legacy_json(self.legacy_json_path)
            except Exception as exc:
                logger.warning("初始化 SQLite LLM 缓存失败: %s", exc)

    def _migrate_legacy_json(self, json_path: Path) -> None:
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw:
                self.set_many(
                    {str(k): v for k, v in raw.items() if isinstance(v, dict)},
                    only_if_missing=True,
                )
        except Exception as exc:
            logger.debug("跳过旧版 JSON 缓存迁移: %s", exc)

    def get(self, key: str) -> Optional[dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._ensure_initialized()
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT payload, created_at FROM llm_cache WHERE cache_key = ?",
                        (key,),
                    ).fetchone()
                    if row is None:
                        return None
                    payload_text, created_at = row
                    if self.ttl_seconds > 0 and (now - float(created_at)) > self.ttl_seconds:
                        conn.execute("DELETE FROM llm_cache WHERE cache_key = ?", (key,))
                        return None
                    conn.execute(
                        "UPDATE llm_cache SET last_accessed_at = ? WHERE cache_key = ?",
                        (now, key),
                    )
                return json.loads(payload_text)
            except Exception as exc:
                logger.warning("读取 LLM 缓存失败: %s", exc)
                return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.set_many({key: value})

    def set_many(
        self,
        items: dict[str, dict[str, Any]],
        *,
        only_if_missing: bool = False,
    ) -> None:
        if not items:
            return
        now = time.time()
        rows = [
            (key, json.dumps(val, ensure_ascii=False), now, now)
            for key, val in items.items()
        ]
        sql = (
            "INSERT OR IGNORE INTO llm_cache (cache_key, payload, created_at, last_accessed_at) VALUES (?, ?, ?, ?)"
            if only_if_missing
            else (
                "INSERT INTO llm_cache (cache_key, payload, created_at, last_accessed_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET "
                "payload = excluded.payload, created_at = excluded.created_at, last_accessed_at = excluded.last_accessed_at"
            )
        )
        with self._lock:
            self._ensure_initialized()
            try:
                with self._connect() as conn:
                    conn.executemany(sql, rows)
                    if self.ttl_seconds > 0:
                        cutoff = now - self.ttl_seconds
                        conn.execute("DELETE FROM llm_cache WHERE created_at < ?", (cutoff,))
                    total = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
                    overflow = int(total) - self.max_entries
                    if overflow > 0:
                        conn.execute(
                            """
                            DELETE FROM llm_cache
                            WHERE cache_key IN (
                                SELECT cache_key FROM llm_cache
                                ORDER BY last_accessed_at ASC
                                LIMIT ?
                            )
                            """,
                            (overflow,),
                        )
            except Exception as exc:
                logger.warning("写入 LLM 缓存失败: %s", exc)

    def export_dict(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._ensure_initialized()
            try:
                with self._connect() as conn:
                    if self.ttl_seconds > 0:
                        rows = conn.execute(
                            "SELECT cache_key, payload FROM llm_cache WHERE created_at >= ?",
                            (now - self.ttl_seconds,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT cache_key, payload FROM llm_cache"
                        ).fetchall()
                return {str(k): json.loads(p) for k, p in rows}
            except Exception:
                return {}
