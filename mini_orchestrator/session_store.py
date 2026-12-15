"""Thread-safe TTL + LRU session store tracking PLAN/EXECUTE state per conversation."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class OrchestratorSession:
    session_id: str
    planner_model: str
    executor_model: str
    state: str = "PLAN"  # "PLAN" | "EXECUTE"
    active_plan: str = ""
    stop_conditions: str = ""
    exec_steps: int = 0
    consecutive_tool_errors: int = 0
    last_error_sig: str = ""
    same_error_count: int = 0
    turn_handoffs: int = 0
    last_model_used: str = ""
    updated_at: float = field(default_factory=time.time)

    def reset_for_new_user_turn(self) -> None:
        self.state = "PLAN"
        self.exec_steps = 0
        self.consecutive_tool_errors = 0
        self.last_error_sig = ""
        self.same_error_count = 0
        self.turn_handoffs = 0


def _extract_first_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _auth_scope_hash(headers: Optional[Dict[str, Any]], user: Optional[str]) -> str:
    if user and isinstance(user, str) and user.strip():
        return hashlib.sha256(user.strip().encode("utf-8")).hexdigest()[:12]
    if headers:
        lower = {str(k).lower(): str(v) for k, v in headers.items() if v is not None}
        for key in ("x-litellm-api-key", "authorization", "x-api-key"):
            val = lower.get(key, "").strip()
            if val:
                return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]
    return "anon"


def derive_session_id(
    messages: List[Dict[str, Any]],
    model: str,
    metadata: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, Any]] = None,
    user: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> str:
    """Derive a collision-free session key scoped by caller identity."""
    scope = _auth_scope_hash(headers, user)

    if headers:
        lower = {str(k).lower(): str(v).strip() for k, v in headers.items() if v is not None}
        for hkey in ("x-litellm-session-id", "x-claude-code-session-id", "x-session-id"):
            val = lower.get(hkey, "")
            if val:
                digest = hashlib.sha256(("%s|%s|%s" % (scope, model, val)).encode("utf-8")).hexdigest()[:20]
                return "s_" + digest

    if isinstance(metadata, dict):
        for mkey in ("session_id", "user_id", "conversation_id"):
            val = str(metadata.get(mkey) or "").strip()
            if val:
                digest = hashlib.sha256(("%s|%s|%s" % (scope, model, val)).encode("utf-8")).hexdigest()[:20]
                return "s_" + digest

    if isinstance(extra_body, dict):
        pck = str(extra_body.get("prompt_cache_key") or "").strip()
        if pck:
            digest = hashlib.sha256(("%s|%s|%s" % (scope, model, pck)).encode("utf-8")).hexdigest()[:20]
            return "s_" + digest

    first_sys = ""
    first_usr = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "system" and not first_sys:
            first_sys = _extract_first_text(msg.get("content"))[:400]
        elif role == "user" and not first_usr:
            first_usr = _extract_first_text(msg.get("content"))[:400]
        if first_sys and first_usr:
            break

    seed = json.dumps([scope, model, first_sys, first_usr], ensure_ascii=False)
    return "s_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:20]


class SessionStore:
    """Thread-safe in-memory TTL + LRU session table."""

    def __init__(self, ttl_sec: float = 7200.0, max_sessions: int = 2000) -> None:
        self.ttl_sec = ttl_sec
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, OrchestratorSession]" = OrderedDict()

    def _evict_locked(self, now: float) -> None:
        expired = [
            sid for sid, sess in self._sessions.items() if now - sess.updated_at > self.ttl_sec
        ]
        for sid in expired:
            del self._sessions[sid]
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def get_or_create(
        self,
        session_id: str,
        planner_model: str,
        executor_model: str,
    ) -> OrchestratorSession:
        now = time.time()
        with self._lock:
            self._evict_locked(now)
            sess = self._sessions.get(session_id)
            if sess is None or sess.planner_model != planner_model or sess.executor_model != executor_model:
                sess = OrchestratorSession(
                    session_id=session_id,
                    planner_model=planner_model,
                    executor_model=executor_model,
                    updated_at=now,
                )
                self._sessions[session_id] = sess
            else:
                sess.updated_at = now
                self._sessions.move_to_end(session_id)
            return sess

    def touch(self, session: OrchestratorSession) -> None:
        with self._lock:
            session.updated_at = time.time()
            self._sessions[session.session_id] = session
            self._sessions.move_to_end(session.session_id)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"active_sessions": len(self._sessions)}

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
