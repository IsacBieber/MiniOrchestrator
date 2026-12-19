"""Configuration & model-pair parsing for the MiniOrchestrator LiteLLM plugin."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def _parse_bool(val: str, default: bool) -> bool:
    if not val or not val.strip():
        return default
    low = val.strip().lower()
    if low in ("0", "false", "no", "off"):
        return False
    if low in ("1", "true", "yes", "on"):
        return True
    return default


def _parse_int(val: str, default: int, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if not val or not val.strip():
        return default
    try:
        parsed = int(val.strip())
    except ValueError:
        return default
    if min_val is not None:
        parsed = max(min_val, parsed)
    if max_val is not None:
        parsed = min(max_val, parsed)
    return parsed


def _parse_float(val: str, default: float, min_val: Optional[float] = None) -> float:
    if not val or not val.strip():
        return default
    try:
        parsed = float(val.strip())
    except ValueError:
        return default
    if min_val is not None:
        parsed = max(min_val, parsed)
    return parsed


def _parse_json_dict(val: str, env_name: str) -> Dict[str, Any]:
    if not val or not val.strip():
        return {}
    try:
        parsed = json.loads(val)
    except json.JSONDecodeError as exc:
        print("[MiniOrchestrator] Invalid JSON in %s (%s); ignoring." % (env_name, exc), file=sys.stderr)
        return {}
    if not isinstance(parsed, dict):
        print("[MiniOrchestrator] %s must be a JSON object; ignoring." % env_name, file=sys.stderr)
        return {}
    return parsed


def _parse_presets(val: str) -> Dict[str, Tuple[str, str]]:
    if not val or not val.strip():
        return {}
    raw = _parse_json_dict(val, "MINI_ORCH_PRESETS")
    presets: Dict[str, Tuple[str, str]] = {}
    for key, pair in raw.items():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            p = str(pair[0]).strip()
            e = str(pair[1]).strip()
            if p and e:
                presets[str(key).strip()] = (p, e)
        elif isinstance(pair, str) and "+" in pair:
            parts = pair.split("+", 1)
            p, e = parts[0].strip(), parts[1].strip()
            if p and e:
                presets[str(key).strip()] = (p, e)
    return presets


def _parse_str_list(val: str) -> List[str]:
    if not val or not val.strip():
        return []
    stripped = val.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in stripped.split(",") if part.strip()]


def parse_model_pair(
    model_name: str, presets: Optional[Dict[str, Tuple[str, str]]] = None
) -> Tuple[str, str]:
    """Resolve model string like 'mini_orchestrator/deepseek-brain+qwen-worker' or preset name into (planner, executor)."""
    if not model_name or not isinstance(model_name, str):
        raise ValueError("Model name must be a non-empty string.")
    name = model_name.strip()
    if name.startswith("mini_orchestrator/"):
        name = name[len("mini_orchestrator/") :]
    if name.startswith("orch/"):
        name = name[len("orch/") :]
    name = name.strip()

    if presets and name in presets:
        return presets[name]

    for sep in ("+", "::", ">"):
        if sep in name:
            left, right = name.split(sep, 1)
            planner = left.strip()
            executor = right.strip()
            if planner and executor:
                return planner, executor

    raise ValueError(
        "Cannot parse orchestrator model %r. Use '<planner>+<executor>' "
        "(e.g. 'mini_orchestrator/deepseek-brain+qwen-worker') or configure MINI_ORCH_PRESETS." % model_name
    )


@dataclass
class OrchestratorConfig:
    presets: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    session_ttl_sec: float = 7200.0
    max_sessions: int = 2000
    same_error_escalate: int = 2
    consecutive_error_escalate: int = 3
    review_checkpoint_steps: int = 12
    max_review_steps: int = 24
    max_internal_handoffs: int = 4
    max_turn_handoffs: int = 16
    keep_recent_tool_results: int = 4
    compress_tool_chars: int = 1200
    compact_batch: int = 4
    require_approval: bool = False
    gateway_only: bool = False
    max_gateway_calls: int = 24
    gateway_parallel_reads: int = 4
    gateway_timeout_sec: float = 30.0
    replay_bytes: int = 16 * 1024 * 1024
    strict_tool_history: str = "auto"
    emit_handoff_banner: bool = False
    session_db: str = ""
    planner_extra_body: Dict[str, Any] = field(default_factory=dict)
    executor_extra_body: Dict[str, Any] = field(default_factory=dict)
    extra_readonly_patterns: List[str] = field(default_factory=list)
    debug: bool = False

    @classmethod
    def from_env(cls) -> "OrchestratorConfig":
        return cls(
            presets=_parse_presets(os.environ.get("MINI_ORCH_PRESETS", "")),
            session_ttl_sec=_parse_float(os.environ.get("MINI_ORCH_SESSION_TTL_SEC", ""), 7200.0, 60.0),
            max_sessions=_parse_int(os.environ.get("MINI_ORCH_MAX_SESSIONS", ""), 2000, 10, 50000),
            same_error_escalate=_parse_int(os.environ.get("MINI_ORCH_SAME_ERROR_ESCALATE", ""), 2, 1, 10),
            consecutive_error_escalate=_parse_int(
                os.environ.get("MINI_ORCH_CONSEC_ERROR_ESCALATE", ""), 3, 1, 20
            ),
            review_checkpoint_steps=_parse_int(os.environ.get("MINI_ORCH_REVIEW_STEPS", ""), 12, 1, 100),
            max_review_steps=_parse_int(os.environ.get("MINI_ORCH_MAX_REVIEW_STEPS", ""), 24, 1, 200),
            max_internal_handoffs=_parse_int(os.environ.get("MINI_ORCH_MAX_INTERNAL_HANDOFFS", ""), 4, 1, 20),
            max_turn_handoffs=_parse_int(os.environ.get("MINI_ORCH_MAX_TURN_HANDOFFS", ""), 16, 1, 100),
            keep_recent_tool_results=_parse_int(os.environ.get("MINI_ORCH_KEEP_RECENT_TOOLS", ""), 4, 0, 20),
            compress_tool_chars=_parse_int(
                os.environ.get("MINI_ORCH_COMPRESS_TOOL_CHARS", ""), 1200, 200, 20000
            ),
            compact_batch=_parse_int(os.environ.get("MINI_ORCH_COMPACT_BATCH", ""), 4, 0, 100),
            require_approval=_parse_bool(os.environ.get("MINI_ORCH_REQUIRE_APPROVAL", ""), False),
            gateway_only=_parse_bool(os.environ.get("MINI_ORCH_GATEWAY_ONLY", ""), False),
            max_gateway_calls=_parse_int(os.environ.get("MINI_ORCH_MAX_GATEWAY_CALLS", ""), 24, 1, 200),
            gateway_parallel_reads=_parse_int(
                os.environ.get("MINI_ORCH_GATEWAY_PARALLEL_READS", ""), 4, 1, 16
            ),
            gateway_timeout_sec=_parse_float(os.environ.get("MINI_ORCH_GATEWAY_TIMEOUT_SEC", ""), 30.0, 0.1),
            replay_bytes=_parse_int(os.environ.get("MINI_ORCH_REPLAY_MIB", ""), 16, 0, 512) * 1024 * 1024,
            strict_tool_history=os.environ.get("MINI_ORCH_STRICT_TOOL_HISTORY", "auto").strip().lower(),
            emit_handoff_banner=_parse_bool(os.environ.get("MINI_ORCH_HANDOFF_BANNER", ""), False),
            session_db=os.environ.get("MINI_ORCH_SESSION_DB", "").strip(),
            planner_extra_body=_parse_json_dict(
                os.environ.get("MINI_ORCH_PLANNER_EXTRA_BODY", ""), "MINI_ORCH_PLANNER_EXTRA_BODY"
            ),
            executor_extra_body=_parse_json_dict(
                os.environ.get("MINI_ORCH_EXECUTOR_EXTRA_BODY", ""), "MINI_ORCH_EXECUTOR_EXTRA_BODY"
            ),
            extra_readonly_patterns=_parse_str_list(os.environ.get("MINI_ORCH_READONLY_PATTERNS", "")),
            debug=_parse_bool(os.environ.get("MINI_ORCH_DEBUG", ""), False),
        )

    def log_debug(self, msg: str) -> None:
        if self.debug:
            print("[MiniOrchestrator] %s" % msg, file=sys.stderr, flush=True)
