"""OpenAI-compatible response parsing and validated LiteLLM streaming fragments."""

from __future__ import annotations

import copy
import json
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple


def _merge_usage(acc: Dict[str, int], u: Optional[Dict[str, Any]]) -> None:
    if not isinstance(u, dict):
        return
    acc["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    acc["completion_tokens"] += int(u.get("completion_tokens") or 0)
    acc["total_tokens"] = acc["prompt_tokens"] + acc["completion_tokens"]


def _parse_json_obj(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    return {}


def _extract_choice_message(resp: Any) -> Tuple[str, List[Dict[str, Any]], str, Dict[str, Any]]:
    """Normalize dict or ModelResponse-like object into (content, tool_calls, finish_reason, usage)."""
    if isinstance(resp, dict):
        choices = resp.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        finish_reason = first.get("finish_reason") or "stop"
        usage = resp.get("usage") or {}
        return str(content), copy.deepcopy(tcs), str(finish_reason), dict(usage)

    # Object attribute access (e.g., litellm.ModelResponse)
    choices = getattr(resp, "choices", None) or []
    first = choices[0] if choices else None
    msg = getattr(first, "message", None)
    content = getattr(msg, "content", None) or ""
    raw_tcs = getattr(msg, "tool_calls", None) or []
    norm_tcs: List[Dict[str, Any]] = []
    for tc in raw_tcs:
        if isinstance(tc, dict):
            norm_tcs.append(copy.deepcopy(tc))
        else:
            fn = getattr(tc, "function", None)
            norm_tcs.append(
                {
                    "id": getattr(tc, "id", "") or "",
                    "type": getattr(tc, "type", "function") or "function",
                    "function": {
                        "name": getattr(fn, "name", "") or "",
                        "arguments": getattr(fn, "arguments", "") or "{}",
                    },
                }
            )
    finish_reason = getattr(first, "finish_reason", None) or "stop"
    raw_usage = getattr(resp, "usage", None)
    if isinstance(raw_usage, dict):
        usage = dict(raw_usage)
    elif raw_usage is not None:
        usage = {
            "prompt_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(raw_usage, "total_tokens", 0) or 0),
        }
    else:
        usage = {}
    return str(content), norm_tcs, str(finish_reason), usage


def _extract_stream_delta(
    chunk: Any,
) -> Tuple[str, List[Dict[str, Any]], Optional[str], Optional[Dict[str, Any]]]:
    """Normalize dict or ModelResponseStream chunk into (text, tool_call_deltas, finish_reason, usage)."""
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        first = choices[0] if choices else {}
        delta = first.get("delta") or {}
        text = delta.get("content") or ""
        tcs = delta.get("tool_calls") or []
        finish_reason = first.get("finish_reason")
        usage = chunk.get("usage")
        return str(text), list(tcs), finish_reason, usage

    choices = getattr(chunk, "choices", None) or []
    first = choices[0] if choices else None
    delta = getattr(first, "delta", None)
    text = (getattr(delta, "content", None) or "") if delta is not None else ""
    raw_tcs = (getattr(delta, "tool_calls", None) or []) if delta is not None else []
    norm_tcs: List[Dict[str, Any]] = []
    for tc in raw_tcs:
        if isinstance(tc, dict):
            norm_tcs.append(tc)
        else:
            fn = getattr(tc, "function", None)
            norm_tcs.append(
                {
                    "index": getattr(tc, "index", 0) or 0,
                    "id": getattr(tc, "id", None),
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": getattr(fn, "name", None) if fn is not None else None,
                        "arguments": getattr(fn, "arguments", None) if fn is not None else None,
                    },
                }
            )
    finish_reason = getattr(first, "finish_reason", None) if first is not None else None
    raw_usage = getattr(chunk, "usage", None)
    usage = None
    if isinstance(raw_usage, dict):
        usage = raw_usage
    elif raw_usage is not None:
        usage = {
            "prompt_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(raw_usage, "total_tokens", 0) or 0),
        }
    return str(text), norm_tcs, finish_reason, usage


def _tc_name(tc: Dict[str, Any]) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    return str(fn.get("name") or "").strip()


def _tc_args(tc: Dict[str, Any]) -> Dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    return _parse_json_obj(fn.get("arguments"))


def _merge_tool_deltas(states: dict, deltas: List[dict]) -> None:
    # A name can arrive in several fragments. Never classify a prefix as a real tool.
    for td in deltas:
        idx = int(td.get("index") or 0)
        st = states.setdefault(idx, {"id": "", "name": "", "parts": []})
        if td.get("id"):
            st["id"] = td["id"]
        fn = td.get("function") or {}
        if fn.get("name"):
            st["name"] += fn["name"]
        if fn.get("arguments") is not None:
            st["parts"].append(fn["arguments"])


def _assemble(states: dict) -> List[dict]:
    return [
        {
            "id": st["id"],
            "type": "function",
            "function": {"name": st["name"], "arguments": "".join(st["parts"])},
        }
        for _, st in sorted(states.items())
    ]


def _issue_call_ids(calls: List[dict], states: dict) -> None:
    """For sessions without a stable ID, a public call ID is also the resumption handle."""
    replacements = {c["id"]: "call_" + uuid.uuid4().hex for c in calls}
    for call in calls:
        call["id"] = replacements[call["id"]]
    for st in states.values():
        st["id"] = replacements.get(st["id"], st["id"])


def _tool_chunks(calls: List[dict], states: dict) -> Iterator[dict]:
    by_id = {st["id"]: st["parts"] for st in states.values()}
    for index, call in enumerate(calls):
        args = by_id.get(call["id"]) or [call["function"]["arguments"]]
        for i, part in enumerate(args):
            yield {
                "index": index,
                "type": "function",
                "id": call["id"] if not i else None,
                "function": {"name": _tc_name(call) if not i else None, "arguments": part},
            }


def _valid_calls(calls: List[dict], allowed: set) -> bool:
    ids = set()
    for call in calls:
        cid = call.get("id")
        if not isinstance(cid, str) or not cid or cid in ids or _tc_name(call) not in allowed:
            return False
        ids.add(cid)
        try:
            if not isinstance(json.loads(call["function"]["arguments"]), dict):
                return False
        except (ValueError, TypeError, KeyError):
            return False
    return True


def _chunk(text: str = "", tool: Optional[dict] = None, final: Optional[dict] = None) -> dict:
    return {
        "index": 0,
        "text": text,
        "tool_use": tool,
        "is_finished": final is not None,
        "finish_reason": final["finish_reason"] if final else "",
        "usage": final["usage"] if final else None,
    }


def _member(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def reasoning_field(packet, streaming: bool) -> Optional[str]:
    """Pass an optional provider field to the private replay buffer only."""
    choices = _member(packet, "choices")
    if not choices:
        return None
    msg = _member(choices[0], "delta" if streaming else "message")
    value = _member(msg, "reasoning_content")
    if not value:
        value = _member(_member(msg, "provider_specific_fields"), "reasoning_content")
    return value if isinstance(value, str) else None
