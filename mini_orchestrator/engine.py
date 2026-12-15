"""Core two-phase orchestration state machine (non-streaming + streaming GenericStreamingChunk)."""

from __future__ import annotations

import copy
import json
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple

from mini_orchestrator.config import OrchestratorConfig, parse_model_pair
from mini_orchestrator.session_store import (
    OrchestratorSession,
    SessionStore,
    derive_session_id,
)
from mini_orchestrator.tool_policy import (
    VIRTUAL_ESCALATE,
    VIRTUAL_EXIT_PLAN,
    VIRTUAL_TOOL_NAMES,
    build_tools_for_role,
    detect_tool_result_errors,
    has_new_user_turn,
    prepare_messages_for_role,
)

# Async callback signature:
#   await backend_call(model, messages, tools, stream, extra_headers, extra_body, passthrough_params)
BackendCaller = Callable[
    [str, List[Dict[str, Any]], List[Dict[str, Any]], bool, Dict[str, str], Dict[str, Any], Dict[str, Any]],
    Awaitable[Any],
]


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


def _extract_stream_delta(chunk: Any) -> Tuple[str, List[Dict[str, Any]], Optional[str], Optional[Dict[str, Any]]]:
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


class OrchestratorEngine:
    """Two-phase PLAN <-> EXECUTE state machine running inside LiteLLM CustomLLM."""

    def __init__(self, config: OrchestratorConfig, store: Optional[SessionStore] = None) -> None:
        self.config = config
        self.store = store if store is not None else SessionStore(
            ttl_sec=config.session_ttl_sec,
            max_sessions=config.max_sessions,
        )

    def _prepare_session_turn(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]],
        headers: Optional[Dict[str, Any]],
        user: Optional[str],
        extra_body: Optional[Dict[str, Any]],
    ) -> Tuple[OrchestratorSession, str]:
        planner, executor = parse_model_pair(model, presets=self.config.presets)
        sid = derive_session_id(
            messages=messages,
            model=model,
            metadata=metadata,
            headers=headers,
            user=user,
            extra_body=extra_body,
        )
        session = self.store.get_or_create(sid, planner, executor)

        if not tools:
            session.reset_for_new_user_turn()
            return session, ""

        if has_new_user_turn(messages):
            session.reset_for_new_user_turn()
            return session, ""

        escalation_reason = ""
        if session.state == "EXECUTE":
            has_err, err_sig = detect_tool_result_errors(messages)
            if has_err:
                session.consecutive_tool_errors += 1
                if err_sig and err_sig == session.last_error_sig:
                    session.same_error_count += 1
                else:
                    session.last_error_sig = err_sig
                    session.same_error_count = 1
            else:
                session.consecutive_tool_errors = 0
                session.last_error_sig = ""
                session.same_error_count = 0

            if session.same_error_count >= self.config.same_error_escalate:
                session.state = "PLAN"
                escalation_reason = "Repeated identical tool/test failure (%dx)." % session.same_error_count
            elif session.consecutive_tool_errors >= self.config.consecutive_error_escalate:
                session.state = "PLAN"
                escalation_reason = (
                    "Too many consecutive tool errors (%dx)." % session.consecutive_tool_errors
                )
            elif session.exec_steps >= self.config.review_checkpoint_steps:
                session.state = "PLAN"
                session.exec_steps = 0
                escalation_reason = (
                    "Reached execution review checkpoint (%d steps)." % self.config.review_checkpoint_steps
                )

        return session, escalation_reason

    def _role_params(
        self,
        session: OrchestratorSession,
        role: str,
        base_headers: Dict[str, Any],
        base_extra_body: Dict[str, Any],
    ) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        if role == "PLAN":
            target_model = session.planner_model
            sticky_id = "orch_%s_plan" % session.session_id
            role_extra = copy.deepcopy(self.config.planner_extra_body)
        else:
            target_model = session.executor_model
            sticky_id = "orch_%s_exec" % session.session_id
            role_extra = copy.deepcopy(self.config.executor_extra_body)

        headers = {str(k): str(v) for k, v in (base_headers or {}).items() if v is not None}
        headers["X-Litellm-Session-Id"] = sticky_id

        merged_extra = copy.deepcopy(base_extra_body or {})
        merged_extra.update(role_extra)
        return target_model, headers, merged_extra

    async def run_completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]],
        headers: Optional[Dict[str, Any]],
        user: Optional[str],
        passthrough_params: Dict[str, Any],
        backend_call: BackendCaller,
    ) -> Dict[str, Any]:
        extra_body = passthrough_params.get("extra_body") if isinstance(passthrough_params.get("extra_body"), dict) else {}
        session, escalation_reason = self._prepare_session_turn(
            model=model,
            messages=messages,
            tools=tools,
            metadata=metadata,
            headers=headers,
            user=user,
            extra_body=extra_body,
        )

        # Plain Q&A (no tools): direct Planner call
        if not tools:
            target_model, req_headers, req_extra = self._role_params(session, "PLAN", headers or {}, extra_body)
            resp = await backend_call(target_model, copy.deepcopy(messages), [], False, req_headers, req_extra, passthrough_params)
            content, tcs, finish_reason, usage = _extract_choice_message(resp)
            session.last_model_used = target_model
            self.store.touch(session)
            total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            _merge_usage(total_usage, usage)
            return {
                "model": model,
                "content": content,
                "tool_calls": tcs,
                "finish_reason": finish_reason,
                "usage": total_usage,
                "state": session.state,
                "model_used": target_model,
            }

        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        working_messages = copy.deepcopy(messages)
        handoffs_this_call = 0

        while True:
            force_direct = session.turn_handoffs >= self.config.max_turn_handoffs
            role = "PLAN" if force_direct else session.state
            target_model, req_headers, req_extra = self._role_params(session, role, headers or {}, extra_body)
            role_msgs = prepare_messages_for_role(
                working_messages,
                role=role,
                target_model=target_model,
                session=session,
                config=self.config,
                escalation_reason=escalation_reason,
                force_direct=force_direct,
            )
            role_tools = build_tools_for_role(tools, role=role, config=self.config, force_direct=force_direct)

            resp = await backend_call(target_model, role_msgs, role_tools, False, req_headers, req_extra, passthrough_params)
            content, tcs, finish_reason, usage = _extract_choice_message(resp)
            _merge_usage(total_usage, usage)
            session.last_model_used = target_model

            virtual_calls = [tc for tc in tcs if _tc_name(tc) in VIRTUAL_TOOL_NAMES]
            real_calls = [tc for tc in tcs if _tc_name(tc) not in VIRTUAL_TOOL_NAMES]

            if virtual_calls and not real_calls and handoffs_this_call < self.config.max_internal_handoffs and not force_direct:
                vcall = virtual_calls[0]
                vname = _tc_name(vcall)
                vargs = _tc_args(vcall)

                if vname == VIRTUAL_EXIT_PLAN:
                    session.active_plan = str(vargs.get("plan") or content or "").strip()
                    session.stop_conditions = str(vargs.get("stop_conditions") or "").strip()
                    session.state = "EXECUTE"
                    session.exec_steps = 0
                    session.consecutive_tool_errors = 0
                    session.last_error_sig = ""
                    session.same_error_count = 0
                    session.turn_handoffs += 1
                    handoffs_this_call += 1
                    escalation_reason = ""
                    # Preserve Planner's plan message inside working_messages only via session.active_plan (clean system anchor)
                    continue

                if vname == VIRTUAL_ESCALATE:
                    esc_reason = str(vargs.get("reason") or "Executor requested planner intervention.").strip()
                    esc_summary = str(vargs.get("summary") or "").strip()
                    escalation_reason = "%s%s" % (esc_reason, ("\nExecutor summary: " + esc_summary) if esc_summary else "")
                    session.state = "PLAN"
                    session.turn_handoffs += 1
                    handoffs_this_call += 1
                    continue

            # Mixed real + virtual calls -> drop virtual call so client executes real read/write tools first
            if real_calls:
                if role == "EXECUTE":
                    session.exec_steps += 1
                self.store.touch(session)
                return {
                    "model": model,
                    "content": content,
                    "tool_calls": real_calls,
                    "finish_reason": "tool_calls",
                    "usage": total_usage,
                    "state": session.state,
                    "model_used": target_model,
                }

            # Plain text response (no tool calls)
            if role == "EXECUTE":
                # Task finished -> return to PLAN for next user message
                session.state = "PLAN"
            self.store.touch(session)
            return {
                "model": model,
                "content": content,
                "tool_calls": [],
                "finish_reason": finish_reason if finish_reason != "tool_calls" else "stop",
                "usage": total_usage,
                "state": session.state,
                "model_used": target_model,
            }

    async def run_streaming(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]],
        headers: Optional[Dict[str, Any]],
        user: Optional[str],
        passthrough_params: Dict[str, Any],
        backend_call: BackendCaller,
    ) -> AsyncIterator[Dict[str, Any]]:
        extra_body = passthrough_params.get("extra_body") if isinstance(passthrough_params.get("extra_body"), dict) else {}
        session, escalation_reason = self._prepare_session_turn(
            model=model,
            messages=messages,
            tools=tools,
            metadata=metadata,
            headers=headers,
            user=user,
            extra_body=extra_body,
        )

        # Plain Q&A (no tools): stream Planner directly
        if not tools:
            target_model, req_headers, req_extra = self._role_params(session, "PLAN", headers or {}, extra_body)
            stream_iter = await backend_call(target_model, copy.deepcopy(messages), [], True, req_headers, req_extra, passthrough_params)
            last_finish = "stop"
            total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            async for raw_chunk in stream_iter:
                txt, _, f_reason, u = _extract_stream_delta(raw_chunk)
                if u:
                    _merge_usage(total_usage, u)
                if f_reason:
                    last_finish = f_reason
                if txt:
                    yield {
                        "text": txt,
                        "tool_use": None,
                        "is_finished": False,
                        "finish_reason": "",
                        "index": 0,
                        "usage": None,
                    }
            session.last_model_used = target_model
            self.store.touch(session)
            yield {
                "text": "",
                "tool_use": None,
                "is_finished": True,
                "finish_reason": last_finish,
                "index": 0,
                "usage": total_usage,
            }
            return

        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        working_messages = copy.deepcopy(messages)
        handoffs_this_call = 0
        out_tool_index_offset = 0
        final_finish_reason = "stop"

        while True:
            force_direct = session.turn_handoffs >= self.config.max_turn_handoffs
            role = "PLAN" if force_direct else session.state
            target_model, req_headers, req_extra = self._role_params(session, role, headers or {}, extra_body)
            role_msgs = prepare_messages_for_role(
                working_messages,
                role=role,
                target_model=target_model,
                session=session,
                config=self.config,
                escalation_reason=escalation_reason,
                force_direct=force_direct,
            )
            role_tools = build_tools_for_role(tools, role=role, config=self.config, force_direct=force_direct)

            stream_iter = await backend_call(target_model, role_msgs, role_tools, True, req_headers, req_extra, passthrough_params)

            # Per-call tool stream tracker keyed by upstream tool_call index
            tool_states: Dict[int, Dict[str, Any]] = {}
            emitted_real_tool_indices: set = set()
            real_index_map: Dict[int, int] = {}
            saw_finish_reason: Optional[str] = None
            captured_text_parts: List[str] = []

            async for raw_chunk in stream_iter:
                txt, tc_deltas, f_reason, u = _extract_stream_delta(raw_chunk)
                if u:
                    _merge_usage(total_usage, u)
                if f_reason:
                    saw_finish_reason = f_reason

                if txt:
                    captured_text_parts.append(txt)
                    yield {
                        "text": txt,
                        "tool_use": None,
                        "is_finished": False,
                        "finish_reason": "",
                        "index": 0,
                        "usage": None,
                    }

                for td in tc_deltas:
                    t_idx = int(td.get("index") if td.get("index") is not None else 0)
                    st = tool_states.setdefault(
                        t_idx,
                        {"id": "", "name": "", "args_parts": [], "kind": "pending", "buffered": []},
                    )
                    if td.get("id"):
                        st["id"] = str(td["id"])
                    fn = td.get("function") if isinstance(td.get("function"), dict) else {}
                    if fn.get("name"):
                        st["name"] = str(fn["name"])
                    arg_frag = fn.get("arguments")
                    if arg_frag is not None:
                        st["args_parts"].append(str(arg_frag))

                    if st["kind"] == "pending":
                        if st["name"]:
                            if st["name"] in VIRTUAL_TOOL_NAMES:
                                st["kind"] = "virtual"
                                st["buffered"].clear()
                            else:
                                st["kind"] = "real"
                                mapped_idx = out_tool_index_offset + len(real_index_map)
                                real_index_map[t_idx] = mapped_idx
                                emitted_real_tool_indices.add(t_idx)
                                # Flush any earlier buffered fragments for this real tool
                                for prev in st["buffered"]:
                                    p_fn = prev.get("function") if isinstance(prev.get("function"), dict) else {}
                                    yield {
                                        "text": "",
                                        "tool_use": {
                                            "id": prev.get("id") or st["id"] or None,
                                            "type": "function",
                                            "function": {
                                                "name": p_fn.get("name"),
                                                "arguments": p_fn.get("arguments") or "",
                                            },
                                            "index": mapped_idx,
                                        },
                                        "is_finished": False,
                                        "finish_reason": "",
                                        "index": 0,
                                        "usage": None,
                                    }
                                st["buffered"].clear()
                                yield {
                                    "text": "",
                                    "tool_use": {
                                        "id": td.get("id") or (st["id"] if not emitted_real_tool_indices else None),
                                        "type": "function",
                                        "function": {
                                            "name": fn.get("name"),
                                            "arguments": arg_frag if arg_frag is not None else "",
                                        },
                                        "index": mapped_idx,
                                    },
                                    "is_finished": False,
                                    "finish_reason": "",
                                    "index": 0,
                                    "usage": None,
                                }
                        else:
                            st["buffered"].append(td)
                    elif st["kind"] == "real":
                        mapped_idx = real_index_map[t_idx]
                        yield {
                            "text": "",
                            "tool_use": {
                                "id": td.get("id"),
                                "type": "function",
                                "function": {
                                    "name": fn.get("name"),
                                    "arguments": arg_frag if arg_frag is not None else "",
                                },
                                "index": mapped_idx,
                            },
                            "is_finished": False,
                            "finish_reason": "",
                            "index": 0,
                            "usage": None,
                        }
                    # If kind == "virtual", swallow silently

            session.last_model_used = target_model

            virtual_states = [st for st in tool_states.values() if st["kind"] == "virtual"]
            real_states = [st for st in tool_states.values() if st["kind"] == "real"]
            out_tool_index_offset += len(real_states)

            if virtual_states and not real_states and handoffs_this_call < self.config.max_internal_handoffs and not force_direct:
                v_st = virtual_states[0]
                vname = v_st["name"]
                vargs = _parse_json_obj("".join(v_st["args_parts"]))

                if vname == VIRTUAL_EXIT_PLAN:
                    session.active_plan = str(vargs.get("plan") or "".join(captured_text_parts) or "").strip()
                    session.stop_conditions = str(vargs.get("stop_conditions") or "").strip()
                    session.state = "EXECUTE"
                    session.exec_steps = 0
                    session.consecutive_tool_errors = 0
                    session.last_error_sig = ""
                    session.same_error_count = 0
                    session.turn_handoffs += 1
                    handoffs_this_call += 1
                    escalation_reason = ""
                    if self.config.emit_handoff_banner:
                        banner = "\n> [Orchestrator] Plan ready -> handing off to `%s`\n\n" % session.executor_model
                        yield {
                            "text": banner,
                            "tool_use": None,
                            "is_finished": False,
                            "finish_reason": "",
                            "index": 0,
                            "usage": None,
                        }
                    continue

                if vname == VIRTUAL_ESCALATE:
                    esc_reason = str(vargs.get("reason") or "Executor requested planner intervention.").strip()
                    esc_summary = str(vargs.get("summary") or "").strip()
                    escalation_reason = "%s%s" % (esc_reason, ("\nExecutor summary: " + esc_summary) if esc_summary else "")
                    session.state = "PLAN"
                    session.turn_handoffs += 1
                    handoffs_this_call += 1
                    if self.config.emit_handoff_banner:
                        banner = "\n> [Orchestrator] Escalating back to `%s` (%s)\n\n" % (
                            session.planner_model,
                            esc_reason[:120],
                        )
                        yield {
                            "text": banner,
                            "tool_use": None,
                            "is_finished": False,
                            "finish_reason": "",
                            "index": 0,
                            "usage": None,
                        }
                    continue

            if real_states:
                if role == "EXECUTE":
                    session.exec_steps += 1
                final_finish_reason = "tool_calls"
            else:
                if role == "EXECUTE":
                    session.state = "PLAN"
                final_finish_reason = saw_finish_reason if saw_finish_reason and saw_finish_reason != "tool_calls" else "stop"
            break

        self.store.touch(session)
        yield {
            "text": "",
            "tool_use": None,
            "is_finished": True,
            "finish_reason": final_finish_reason,
            "index": 0,
            "usage": total_usage,
        }
