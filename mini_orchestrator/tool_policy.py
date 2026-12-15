"""Read-only tool filtering, virtual handoff tools, error detection, and cross-model sanitization."""

from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.session_store import OrchestratorSession

VIRTUAL_EXIT_PLAN = "exit_plan_mode"
VIRTUAL_ESCALATE = "escalate_to_planner"
VIRTUAL_TOOL_NAMES = {VIRTUAL_EXIT_PLAN, VIRTUAL_ESCALATE}

EXIT_PLAN_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": VIRTUAL_EXIT_PLAN,
        "description": (
            "Finish read-only planning and hand off execution to the fast worker model. "
            "Call this once you have inspected the relevant files and have a concrete, bounded plan."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {
                    "type": "string",
                    "description": "Concrete step-by-step plan naming target files, exact changes, and verification commands.",
                },
                "stop_conditions": {
                    "type": "string",
                    "description": "When the executor must stop and call escalate_to_planner (missing interface, repeated test failure, etc.).",
                },
            },
            "required": ["plan"],
        },
    },
}

ESCALATE_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": VIRTUAL_ESCALATE,
        "description": (
            "Stop execution and hand control back to the Planner brain when you hit an unexpected "
            "blocker, repeated test failure, missing design decision, or an assumption in the plan is false."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "What failed or what needs a planning decision.",
                },
                "summary": {
                    "type": "string",
                    "description": "What edits/checks have already been completed so far.",
                },
            },
            "required": ["reason"],
        },
    },
}

_DENY_WRITE_EXEC_RE = re.compile(
    r"(?:^|[_\-\./:])("
    r"write|edit|patch|replace|create|delete|remove|unlink|rm|mv|rename|move|"
    r"bash|shell|exec|execute|run_?command|run_?shell|terminal|cmd|"
    r"commit|push|apply|insert|append|mkdir|install|kill|manage|notebook_edit|"
    r"multi_edit|str_replace"
    r")(?:$|[_\-\./:])",
    re.IGNORECASE,
)

_ALLOW_READONLY_RE = re.compile(
    r"(?:^|[_\-\./:])("
    r"read|view|get|list|ls|find|glob|grep|search|rg|ripgrep|"
    r"fetch|web_?search|web_?fetch|inspect|show|cat|stat|tree|outline|"
    r"symbol|definition|references|diagnostics|diff|status|log|head|tail|"
    r"codebase_?search|file_?search|grep_?search|find_?by_?name|list_?dir|"
    r"ask_?question|todo_?read"
    r")(?:$|[_\-\./:])",
    re.IGNORECASE,
)

_GIT_READONLY_RE = re.compile(r"\bgit[_\-]?(?:status|diff|log|show|branch)\b", re.IGNORECASE)

_TOOL_ERROR_PATTERNS = (
    re.compile(r"\bexit[_\s]?code\s*[:=]\s*[1-9]\d*", re.IGNORECASE),
    re.compile(r"\breturned?\s+(?:non-zero|exit)\s+(?:code|status)\s*[:=]?\s*[1-9]\d*", re.IGNORECASE),
    re.compile(r"\btraceback\s*\(most recent call last\)", re.IGNORECASE),
    re.compile(r"\b(?:AssertionError|SyntaxError|TypeError|NameError|ImportError|ModuleNotFoundError|RuntimeError)\b"),
    re.compile(r"(?:^|\n)\s*(?:FAILED|ERROR|FATAL)\b"),
    re.compile(r"\bcommand failed\b", re.IGNORECASE),
    re.compile(r"\bno such file or directory\b", re.IGNORECASE),
    re.compile(r"\bpermission denied\b", re.IGNORECASE),
)


def extract_tool_name(tool_def: Dict[str, Any]) -> str:
    if not isinstance(tool_def, dict):
        return ""
    fn = tool_def.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"]).strip()
    if tool_def.get("name"):
        return str(tool_def["name"]).strip()
    return ""


def is_readonly_tool(tool_name: str, extra_readonly_patterns: Optional[List[str]] = None) -> bool:
    name = (tool_name or "").strip()
    if not name or name in VIRTUAL_TOOL_NAMES:
        return False

    for raw in extra_readonly_patterns or []:
        try:
            if re.search(raw, name, re.IGNORECASE):
                return True
        except re.error:
            pass

    if _GIT_READONLY_RE.search(name):
        return True

    if _DENY_WRITE_EXEC_RE.search(name):
        return False

    if _ALLOW_READONLY_RE.search(name):
        return True

    return False


def filter_readonly_tools(
    tools: Optional[List[Dict[str, Any]]],
    extra_readonly_patterns: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    if not tools:
        return []
    return [
        copy.deepcopy(t)
        for t in tools
        if is_readonly_tool(extract_tool_name(t), extra_readonly_patterns=extra_readonly_patterns)
    ]


def build_tools_for_role(
    tools: Optional[List[Dict[str, Any]]],
    role: str,
    config: OrchestratorConfig,
    force_direct: bool = False,
) -> List[Dict[str, Any]]:
    raw_tools = [copy.deepcopy(t) for t in (tools or []) if isinstance(t, dict)]
    if not raw_tools or force_direct:
        return raw_tools

    if role == "PLAN":
        readonly = filter_readonly_tools(raw_tools, extra_readonly_patterns=config.extra_readonly_patterns)
        readonly.append(copy.deepcopy(EXIT_PLAN_TOOL_SCHEMA))
        return readonly

    # EXECUTE role gets all client tools + escalate_to_planner
    with_escalate = list(raw_tools)
    with_escalate.append(copy.deepcopy(ESCALATE_TOOL_SCHEMA))
    return with_escalate


def has_new_user_turn(messages: List[Dict[str, Any]]) -> bool:
    """Return True when the latest message is a fresh user prompt (not trailing tool results)."""
    if not messages:
        return False
    last = messages[-1]
    if not isinstance(last, dict):
        return False
    return last.get("role") == "user"


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def detect_tool_result_errors(messages: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Inspect trailing role=='tool' messages since last assistant message for failure signals."""
    trailing_tools: List[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            trailing_tools.append(_content_to_text(msg.get("content")))
        elif role == "assistant":
            break
        else:
            break

    if not trailing_tools:
        return False, ""

    combined = "\n".join(reversed(trailing_tools))
    matched = any(pat.search(combined) for pat in _TOOL_ERROR_PATTERNS)
    if not matched:
        return False, ""

    tail = combined[-500:]
    normalized = re.sub(r"\b\d+(?:\.\d+)?s\b", "<TIME>", tail)
    normalized = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", normalized)
    sig = hashlib.sha256(normalized.strip().encode("utf-8", errors="replace")).hexdigest()[:16]
    return True, sig


def _compress_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max(120, int(max_chars * 0.4))
    tail = max(120, max_chars - head - 60)
    omitted = len(text) - head - tail
    return text[:head] + ("\n... [compressed %d chars for planner] ...\n" % omitted) + text[-tail:]


def _sanitize_assistant_msg(msg: Dict[str, Any], strip_thinking: bool) -> None:
    if not strip_thinking:
        return
    msg.pop("reasoning_content", None)
    msg.pop("reasoning", None)
    content = msg.get("content")
    if isinstance(content, list):
        filtered = [
            blk
            for blk in content
            if not (isinstance(blk, dict) and blk.get("type") in ("thinking", "redacted_thinking"))
        ]
        msg["content"] = filtered if filtered else ""


def _append_system_instruction(messages: List[Dict[str, Any]], instruction: str) -> None:
    if not instruction.strip():
        return
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            existing = msg.get("content")
            if isinstance(existing, str):
                msg["content"] = (existing.rstrip() + "\n\n" + instruction).strip()
            elif isinstance(existing, list):
                existing.append({"type": "text", "text": "\n\n" + instruction})
            else:
                msg["content"] = instruction
            return
    messages.insert(0, {"role": "system", "content": instruction})


def prepare_messages_for_role(
    messages: List[Dict[str, Any]],
    role: str,
    target_model: str,
    session: OrchestratorSession,
    config: OrchestratorConfig,
    escalation_reason: str = "",
    force_direct: bool = False,
) -> List[Dict[str, Any]]:
    copied = copy.deepcopy(messages)
    strip_thinking = bool(session.last_model_used and session.last_model_used != target_model)

    # Identify indices of trailing/recent tool messages to preserve intact
    tool_indices = [i for i, m in enumerate(copied) if isinstance(m, dict) and m.get("role") == "tool"]
    keep_from = (
        tool_indices[-config.keep_recent_tool_results]
        if config.keep_recent_tool_results > 0 and len(tool_indices) > config.keep_recent_tool_results
        else (len(copied) if config.keep_recent_tool_results == 0 else 0)
    )

    for idx, msg in enumerate(copied):
        if not isinstance(msg, dict):
            continue
        mrole = msg.get("role")
        if mrole == "assistant":
            _sanitize_assistant_msg(msg, strip_thinking=strip_thinking)
        elif mrole == "tool" and role == "PLAN" and idx < keep_from:
            content = msg.get("content")
            if isinstance(content, str) and len(content) > config.compress_tool_chars:
                msg["content"] = _compress_text(content, config.compress_tool_chars)

    if force_direct:
        _append_system_instruction(
            copied,
            "[Orchestrator Notice] Handoff limit reached; complete the remaining task directly with full tools.",
        )
        return copied

    if role == "PLAN":
        parts = [
            "[Orchestrator Mode: PLAN (Read-Only)]",
            "You are the Planner model. Only read-only tools are enabled right now.",
            "- For pure Q&A or small explanations, answer the user directly in text.",
            "- For code modifications, inspect relevant files first, then call `exit_plan_mode(plan, stop_conditions)` "
            "to hand execution off to the fast Executor model.",
        ]
        if escalation_reason:
            parts.append("- **Escalation from Executor**: %s" % escalation_reason)
            if session.active_plan:
                parts.append("- **Previous Plan**:\n%s" % session.active_plan)
            parts.append("Review the failure/state above, adjust the plan, and call `exit_plan_mode` (or answer directly if resolved).")
        _append_system_instruction(copied, "\n".join(parts))
        return copied

    # EXECUTE mode
    exec_parts = [
        "[Orchestrator Mode: EXECUTE]",
        "You are the fast Executor model carrying out the Planner's blueprint.",
        "Follow the plan strictly. If an assumption fails, tests fail repeatedly, or you need a new design decision, "
        "immediately call `escalate_to_planner(reason, summary)` instead of guessing.",
    ]
    if session.active_plan:
        exec_parts.append("## Active Plan\n%s" % session.active_plan)
    if session.stop_conditions:
        exec_parts.append("## Escalate Back If\n%s" % session.stop_conditions)
    _append_system_instruction(copied, "\n\n".join(exec_parts))
    return copied
