"""Conversation state with short atomic transactions and revocable request ownership."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class OrchestratorSession:
    session_id: str
    planner_model: str
    executor_model: str
    state: str = "PLAN"
    active_plan: str = ""
    stop_conditions: str = ""
    plan_revision: int = 0
    review_reason: str = ""
    report: str = ""
    exec_steps: int = 0
    review_after: int = 0
    clean_segment: bool = True
    extendible: bool = False
    approval_required: bool = False
    awaiting_plan_text: bool = False
    approval_id: str = ""
    text_only: bool = False
    server_tools: bool = False
    cancellation: bool = False
    consecutive_tool_errors: int = 0
    same_error_count: int = 0
    last_error_sig: str = ""
    failed_checks: Dict[str, int] = field(default_factory=dict)
    pending: Dict[str, str] = field(default_factory=dict)
    # A committed internal switch can be retried until an external reply is published.
    retry_ids: List[str] = field(default_factory=list)
    turn_handoffs: int = 0
    last_model_used: str = ""
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    owner: str = ""
    scope: str = ""

    def reset_for_new_user_turn(self) -> None:
        fresh = OrchestratorSession(
            self.session_id, self.planner_model, self.executor_model, owner=self.owner, scope=self.scope
        )
        self.__dict__.update(fresh.__dict__)

    def start_execution(self, plan: str, conditions: str, *, approved: bool = False) -> None:
        self.active_plan = plan
        self.stop_conditions = conditions
        if not approved:
            self.plan_revision += 1
        self.state = "EXECUTE"
        self.report = self.review_reason = self.last_error_sig = ""
        self.exec_steps = self.same_error_count = self.consecutive_tool_errors = 0
        self.failed_checks.clear()
        self.extendible = False
        self.clean_segment = True
        self.approval_id = ""


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def caller_scope(model: str, metadata: Optional[dict], headers: Optional[dict], user: Optional[str]) -> str:
    """Namespacing only. Authentication belongs to the proxy."""
    h = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    meta = metadata or {}
    principal = [
        str(meta.get(k) or "")
        for k in (
            "user_api_key_org_id",
            "user_api_key_team_id",
            "user_api_key_project_id",
            "user_api_key_user_id",
            "user_api_key_hash",
            "user_api_key",
        )
    ]
    auth = next((h[k] for k in ("x-litellm-api-key", "authorization", "x-api-key") if h.get(k)), "")
    return _digest(model, principal, auth, str(meta.get("user_api_key_end_user_id") or user or ""))


def derive_session_id(
    messages: List[Dict[str, Any]],
    model: str,
    metadata: Optional[dict] = None,
    headers: Optional[dict] = None,
    user: Optional[str] = None,
    extra_body: Optional[dict] = None,
) -> str:
    """An opener, user ID or prompt-cache key is never a conversation identifier."""
    scope = caller_scope(model, metadata, headers, user)
    h = {str(k).lower(): v for k, v in (headers or {}).items()}
    for source, keys in (
        (h, ("x-litellm-session-id", "x-claude-code-session-id", "x-session-id")),
        (metadata or {}, ("session_id", "conversation_id")),
        (extra_body or {}, ("session_id", "conversation_id")),
    ):
        for key in keys:
            value = str(source.get(key) or "").strip()
            if value:
                return "s_" + _digest(scope, value)
    return "tmp_" + uuid.uuid4().hex


class SessionConflict(Exception):
    """The gateway cannot safely resume the requested tool turn."""


class SessionStore:
    """SQLite in memory by default. A local file shares state across proxy workers.

    No transaction spans inference. A newer request claims a new owner token, so
    a slow reply from a superseded turn cannot publish its tool calls.
    """

    def __init__(self, ttl_sec: float = 7200.0, max_sessions: int = 2000, db_path: str = "") -> None:
        self.ttl_sec = ttl_sec
        self.max_sessions = max_sessions
        self._path = db_path or ":memory:"
        self._lock = threading.Lock()
        self._db: Optional[sqlite3.Connection] = None
        self._pid = 0

    async def run(self, operation, *args):
        """Keep synchronous SQLite file IO and busy waits off the inference event loop."""
        if self._path == ":memory:":
            return operation(*args)
        return await asyncio.to_thread(operation, *args)

    def _connection(self) -> sqlite3.Connection:
        if self._db is None or self._pid != os.getpid():
            db = sqlite3.connect(self._path, check_same_thread=False, timeout=3)
            if self._path != ":memory:":
                # Concurrent workers can race while a new database enters WAL mode.
                for attempt in range(6):
                    try:
                        db.execute("PRAGMA journal_mode=WAL").fetchone()
                        break
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or attempt == 5:
                            db.close()
                            raise
                        time.sleep(0.01 * (attempt + 1))
                db.execute("PRAGMA synchronous=FULL")
            db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS orch_sessions(
                    sid TEXT PRIMARY KEY, owner TEXT NOT NULL, touched REAL NOT NULL, data TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS orch_age ON orch_sessions(touched);
                CREATE TABLE IF NOT EXISTS orch_calls(
                    token TEXT, sid TEXT REFERENCES orch_sessions(sid) ON DELETE CASCADE,
                    PRIMARY KEY(token, sid));
                CREATE INDEX IF NOT EXISTS orch_parent ON orch_calls(sid);
                CREATE TABLE IF NOT EXISTS orch_approvals(
                    token TEXT PRIMARY KEY, sid TEXT UNIQUE REFERENCES orch_sessions(sid) ON DELETE CASCADE);
            """)
            self._db, self._pid = db, os.getpid()
        return self._db

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            db = self._connection()
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db

    def _prune(self, db: sqlite3.Connection, now: float) -> None:
        db.execute("DELETE FROM orch_sessions WHERE touched < ?", (now - self.ttl_sec,))
        db.execute(
            """DELETE FROM orch_sessions WHERE sid IN
                      (SELECT sid FROM orch_sessions ORDER BY touched DESC, rowid DESC LIMIT -1 OFFSET ?)""",
            (self.max_sessions,),
        )

    def checkout(
        self,
        sid: str,
        planner: str,
        executor: str,
        scope: str = "",
        call_ids: Optional[List[str]] = None,
        new_user: bool = False,
        approval_id: str = "",
    ) -> OrchestratorSession:
        if sid.startswith("tmp_") and not call_ids and not approval_id:
            # Until a public call/approval ID exists, nobody can resume this request.
            # A text-only turn should never evict somebody else's active task.
            return OrchestratorSession(sid, planner, executor, scope=scope)
        with self._transaction() as db:
            now = time.time()
            db.execute("DELETE FROM orch_sessions WHERE touched < ?", (now - self.ttl_sec,))
            if approval_id:
                found = db.execute(
                    "SELECT sid FROM orch_approvals WHERE token=?", (_digest(scope, approval_id),)
                ).fetchone()
                if not found or (not sid.startswith("tmp_") and sid != found[0]):
                    raise SessionConflict("计划编号已过期或不属于当前会话，未执行。")
                sid = found[0]
            elif sid.startswith("tmp_") and call_ids:
                matches = set()
                for cid in call_ids:
                    rows = db.execute(
                        "SELECT sid FROM orch_calls WHERE token=? LIMIT 2", (_digest(scope, cid),)
                    ).fetchall()
                    matches.update(row[0] for row in rows)
                if len(matches) > 1:
                    raise SessionConflict("工具调用 ID 对应多个会话，请提供独立的会话 ID。")
                if matches:
                    sid = matches.pop()
            row = db.execute("SELECT data FROM orch_sessions WHERE sid=?", (sid,)).fetchone()
            s = (
                OrchestratorSession(**json.loads(row[0]))
                if row
                else OrchestratorSession(sid, planner, executor, scope=scope)
            )
            if (s.scope, s.planner_model, s.executor_model) != (scope, planner, executor):
                raise SessionConflict("会话身份或模型组合不一致。")
            if approval_id and (s.state != "AWAITING_APPROVAL" or s.approval_id != approval_id):
                raise SessionConflict("没有匹配的待确认计划。")
            if call_ids and not new_user:
                if (
                    row
                    and call_ids != s.retry_ids
                    and (set(call_ids) != set(s.pending) or len(call_ids) != len(s.pending))
                ):
                    raise SessionConflict("工具结果已处理、未到齐或已过期，已暂停以免重复执行。")
                if not row:
                    raise SessionConflict("工具结果没有匹配的待执行任务，请发送新指令核对现场。")
            s.owner = uuid.uuid4().hex
            db.execute(
                """INSERT INTO orch_sessions VALUES(?,?,?,?)
                          ON CONFLICT(sid) DO UPDATE SET owner=excluded.owner, touched=excluded.touched""",
                (sid, s.owner, now, json.dumps(vars(s), ensure_ascii=False) if not row else "{}"),
            )
            if not row:
                self._prune(db, now)
            return s

    def touch(self, session: OrchestratorSession) -> None:
        transient = not session.owner and session.session_id.startswith("tmp_")
        if transient and not session.pending and not session.approval_id:
            return
        with self._transaction() as db:
            now = time.time()
            if transient:
                session.owner = uuid.uuid4().hex
                db.execute(
                    "INSERT INTO orch_sessions VALUES(?,?,?,?)",
                    (session.session_id, session.owner, now, json.dumps(vars(session), ensure_ascii=False)),
                )
                self._prune(db, now)
            else:
                saved = db.execute(
                    """UPDATE orch_sessions SET touched=?,data=? WHERE sid=? AND owner=?""",
                    (now, json.dumps(vars(session), ensure_ascii=False), session.session_id, session.owner),
                )
                if not saved.rowcount:
                    raise SessionConflict("此回复已被新的会话请求取代，未下发旧操作。")
            if session.state == "AWAITING_APPROVAL":
                db.execute(
                    "INSERT OR REPLACE INTO orch_approvals VALUES(?,?)",
                    (_digest(session.scope, session.approval_id), session.session_id),
                )
            else:
                db.execute("DELETE FROM orch_approvals WHERE sid=?", (session.session_id,))
            if session.session_id.startswith("tmp_"):
                # Retain old bindings until expiry to reject retries and ambiguous IDs.
                db.executemany(
                    "INSERT OR IGNORE INTO orch_calls VALUES(?,?)",
                    [(_digest(session.scope, cid), session.session_id) for cid in session.pending],
                )

    def check_owner(self, session: OrchestratorSession) -> None:
        """A later message may have interrupted the task while the model was working."""
        with self._lock:
            row = (
                self._connection()
                .execute("SELECT owner FROM orch_sessions WHERE sid=?", (session.session_id,))
                .fetchone()
            )
        if row != (session.owner,):
            raise SessionConflict("此任务已被新请求取代，未继续调用网关工具。")

    def stats(self) -> Dict[str, int]:
        with self._transaction() as db:
            return {"active_sessions": db.execute("SELECT COUNT(*) FROM orch_sessions").fetchone()[0]}

    def clear(self) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM orch_sessions")

    def __del__(self) -> None:
        if getattr(self, "_db", None) is not None:
            self._db.close()

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
