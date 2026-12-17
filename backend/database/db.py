"""Thread-safe SQLite database manager for chat history, model metadata, and training logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Manages SQLite persistence for Benchless."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tokens_generated INTEGER DEFAULT 0,
                duration_ms REAL DEFAULT 0.0,
                model_step INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id TEXT PRIMARY KEY,
                dataset_name TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                total_steps INTEGER NOT NULL,
                current_step INTEGER NOT NULL DEFAULT 0,
                final_train_loss REAL,
                final_val_loss REAL,
                device TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT
            );

            CREATE TABLE IF NOT EXISTS training_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                train_loss REAL NOT NULL,
                val_loss REAL,
                lr REAL NOT NULL,
                step_time_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_metadata (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                checkpoint_path TEXT,
                num_params INTEGER NOT NULL,
                vocab_size INTEGER NOT NULL,
                embed_dim INTEGER NOT NULL,
                num_layers INTEGER NOT NULL,
                num_heads INTEGER NOT NULL,
                max_seq_len INTEGER NOT NULL,
                training_step INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Chat Sessions & Messages
    # ------------------------------------------------------------------
    def create_chat_session(self, title: str = "New Chat") -> Dict[str, Any]:
        session_id = str(uuid.uuid4())
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO chat_sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )
            self._conn.commit()
        return {"id": session_id, "title": title, "created_at": now, "updated_at": now}

    def list_chat_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.id = m.session_id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_chat_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tokens_generated: int = 0,
        duration_ms: float = 0.0,
        model_step: int = 0,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock:
            if not self.get_chat_session(session_id):
                self._conn.execute(
                    "INSERT INTO chat_sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, content[:40] or "Chat", now, now),
                )
            cur = self._conn.execute(
                """
                INSERT INTO chat_messages
                (session_id, role, content, tokens_generated, duration_ms, model_step, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tokens_generated, duration_ms, model_step, now),
            )
            # Update session title from first user message if still default.
            if role == "user":
                session = self.get_chat_session(session_id)
                if session and session["title"] in ("New Chat", "Chat"):
                    new_title = content.strip().replace("\n", " ")[:48] or "New Chat"
                    self._conn.execute(
                        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (new_title, now, session_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                        (now, session_id),
                    )
            else:
                self._conn.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )
            self._conn.commit()
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "tokens_generated": tokens_generated,
            "duration_ms": duration_ms,
            "model_step": model_step,
            "created_at": now,
        }

    def clear_chat_session(self, session_id: str) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            self._conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                ("New Chat", now, session_id),
            )
            self._conn.commit()

    def delete_chat_session(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
            self._conn.commit()

    def clear_all_chats(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chat_messages")
            self._conn.execute("DELETE FROM chat_sessions")
            self._conn.commit()

    # ------------------------------------------------------------------
    # Training Runs & Metrics
    # ------------------------------------------------------------------
    def create_training_run(
        self,
        dataset_name: str,
        config: Dict[str, Any],
        total_steps: int,
        device: str,
        initial_step: int = 0,
    ) -> str:
        run_id = str(uuid.uuid4())
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO training_runs
                (id, dataset_name, status, config_json, total_steps, current_step, device, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, dataset_name, "running", json.dumps(config), total_steps, initial_step, device, now),
            )
            self._conn.commit()
        return run_id

    def log_training_metric(
        self,
        run_id: str,
        step: int,
        train_loss: float,
        val_loss: Optional[float],
        lr: float,
        step_time_ms: float,
    ) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO training_metrics
                (run_id, step, train_loss, val_loss, lr, step_time_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, step, train_loss, val_loss, lr, step_time_ms, now),
            )
            self._conn.execute(
                "UPDATE training_runs SET current_step = ?, final_train_loss = ?, final_val_loss = COALESCE(?, final_val_loss) WHERE id = ?",
                (step, train_loss, val_loss, run_id),
            )
            self._conn.commit()

    def finish_training_run(
        self,
        run_id: str,
        status: str,
        current_step: int,
        final_train_loss: Optional[float],
        final_val_loss: Optional[float],
    ) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                UPDATE training_runs
                SET status = ?, current_step = ?, final_train_loss = ?, final_val_loss = COALESCE(?, final_val_loss), ended_at = ?
                WHERE id = ?
                """,
                (status, current_step, final_train_loss, final_val_loss, now, run_id),
            )
            self._conn.commit()

    def get_latest_training_run(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM training_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        return d

    def get_training_metrics(self, run_id: Optional[str] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        with self._lock:
            if run_id is None:
                latest = self._conn.execute(
                    "SELECT id FROM training_runs ORDER BY started_at DESC LIMIT 1"
                ).fetchone()
                if not latest:
                    return []
                run_id = latest["id"]
            rows = self._conn.execute(
                """
                SELECT step, train_loss, val_loss, lr, step_time_ms, created_at
                FROM training_metrics
                WHERE run_id = ?
                ORDER BY step ASC
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_training_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM training_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json"))
            results.append(d)
        return results

    # ------------------------------------------------------------------
    # Model Metadata
    # ------------------------------------------------------------------
    def upsert_model_metadata(
        self,
        name: str,
        checkpoint_path: Optional[str],
        num_params: int,
        vocab_size: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        max_seq_len: int,
        training_step: int,
    ) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO model_metadata
                (id, name, checkpoint_path, num_params, vocab_size, embed_dim, num_layers, num_heads, max_seq_len, training_step, updated_at)
                VALUES ('active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    checkpoint_path=excluded.checkpoint_path,
                    num_params=excluded.num_params,
                    vocab_size=excluded.vocab_size,
                    embed_dim=excluded.embed_dim,
                    num_layers=excluded.num_layers,
                    num_heads=excluded.num_heads,
                    max_seq_len=excluded.max_seq_len,
                    training_step=excluded.training_step,
                    updated_at=excluded.updated_at
                """,
                (
                    name,
                    checkpoint_path,
                    num_params,
                    vocab_size,
                    embed_dim,
                    num_layers,
                    num_heads,
                    max_seq_len,
                    training_step,
                    now,
                ),
            )
            self._conn.commit()

    def get_active_model_metadata(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_metadata WHERE id = 'active'"
            ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
